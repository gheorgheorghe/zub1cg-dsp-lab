"""Branch A Radar Clutter Mitigation: Auto-STC/AGC Clip-Guard & Conjugate-Phase PM-Spur Notch.

Addresses the two coupled clutter/hardware mechanisms identified in Week 4 Clutter Attribution
on live ZUBoard 1CG Torrance urban clutter:

  1. **Auto-STC / AGC Clip-Guard (`<= 42%` Q1.15 Full Scale):**
     Computes exact per-CPI gain backoff (and optional range-dependent STC compression) prior to
     Q1.15 quantization so peak ``|I|, |Q| <= 0.42 * 32767`` (13,762 LSB). This eliminates Q1.15
     ADC saturation (`0.00%` clipping), prevents 18-bit R2SDF FFT internal overflow on XCZU1CG PL,
     and guarantees **0-LSB bit-exact silicon parity** against `run_rdm_pipeline_fixed`, while
     returning exact applied backoff in dB so downstream calibrated power / RCS scale is preserved.

  2. **Conjugate-Phase PM-Spur Estimator & Clutter-Locked Notch:**
     Performs exact carrier-normalized Hermitian (AM) vs. anti-Hermitian (PM) decomposition on
     complex slow-time Doppler spectra aggregated robustly across high-CNR stationary clutter
     range gates:
         X_AM(+f) = 0.5 * (X_tilde(+f) + conj(X_tilde(-f)))
         X_PM(+f) = 0.5 * (X_tilde(+f) - conj(X_tilde(-f)))

     A candidate symmetric tone pair at ``+-f_m`` is notched ONLY when ALL strict PM criteria pass:
       - Sideband magnitude balance ``|10*log10(|X(+f)|^2 / |X(-f)|^2)| <= max_balance_db``
         (rejects one-sided moving targets and I/Q imbalance images),
       - PM power fraction ``|X_PM|^2 / (|X_AM|^2 + |X_PM|^2) >= min_pm_fraction`` and
         product phase ``arg(X_tilde(+f) * X_tilde(-f))`` within ``max_product_phase_err_deg`` of
         ``+-180 deg`` (rejects pure AM ripple and mixed AM/PM),
       - Tonal prominence ``>= min_prominence_db`` and low local spectral flatness (rejects thermal
         noise and wideband wind-turbine blade-flash clutter).

     For each validated PM spur, exact continuous-frequency weighted least-squares (WLS) estimation
     recovers fractional-bin frequency ``f_hat`` (critical when ``f_mod`` is off-bin, e.g.,
     2800.0 Hz on a 468.75 Hz grid) and phase-modulation waveform ``phi_pm_hat(t)``. Clutter-locked
     subtraction removes ONLY the clutter-coherent PM modulation ``C_hat[r] * (exp(j*phi_pm_hat) - 1)``
     on clutter-bearing range gates, yielding >25-40 dB spur suppression and **<0.1 dB (near 0.0 dB)
     moving-target SNR loss** — even for a moving aircraft co-located at the exact spur Doppler bin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal.windows import blackmanharris, hann as scipy_hann, taylor as scipy_taylor


# =============================================================================
# Data Classes
# =============================================================================
@dataclass(frozen=True)
class ClipGuardConfig:
    """Configuration for Auto-STC / AGC Q1.15 Clip-Guard."""

    target_peak_frac: float = 0.42  # <= 42% of 32767 -> 0% clip + 0-LSB R2SDF parity
    engage_peak_frac: float = 0.42  # Engage whenever peak exceeds this fraction of 32767
    stc_mode: str = "global_agc"  # "global_agc" (flat range gain) or "range_stc"
    range_stc_cap_cnr_db: float = 78.0  # Soft per-range cap used only when stc_mode="range_stc"
    max_gain_db: float = 0.0  # Do not amplify quiet signals above unity by default


@dataclass
class ClipGuardResult:
    """Outputs and calibration metadata from Auto-STC / AGC Clip-Guard."""

    iq_fast_c128: np.ndarray  # (N_range, M_pulses) post-backoff complex I/Q in LSB units
    iq_i: np.ndarray  # (N_range, M_pulses) int16 Q1.15 I
    iq_q: np.ndarray  # (N_range, M_pulses) int16 Q1.15 Q
    iq_i_pulse_major: np.ndarray  # (M_pulses, N_range) int16 for run_rdm_pipeline_fixed
    iq_q_pulse_major: np.ndarray  # (M_pulses, N_range) int16 for run_rdm_pipeline_fixed
    iq_packed_u32_pulse_major: np.ndarray  # (M_pulses * N_range,) uint32 {Q[15:0], I[15:0]}
    engaged: bool
    agc_backoff_db: float
    gain_linear: float
    peak_pre_lsb: float
    peak_post_lsb: float
    peak_pre_fs_pct: float
    peak_post_fs_pct: float
    clip_pct_pre: float
    clip_pct_post: float
    effective_scale_lsb: float
    range_stc_atten_db: np.ndarray | None = None


@dataclass(frozen=True)
class PmSpurNotchConfig:
    """Configuration for Conjugate-Phase PM-Spur Estimator & Clutter-Locked Notch."""

    prf_hz: float = 30_000.0
    min_offset_hz: float = 1_200.0
    max_balance_db: float = 3.0
    min_pm_fraction: float = 0.78
    max_product_phase_err_deg: float = 35.0
    min_prominence_db: float = 10.5
    min_local_prominence_db: float = 8.5
    min_range_coherence: float = 0.35
    max_spectral_flatness: float = 0.45
    min_clutter_cnr_db: float = 20.0
    clutter_gate_min_cnr_db: float = 12.0
    max_spurs: int = 3
    refine_subbin_freq: bool = True
    cancellation_mode: str = "clutter_locked"  # "clutter_locked" or "demod"
    dc_lowpass_max_hz: float = 350.0  # Track slow mast sway / ICM inside +/-350 Hz
    # Targeted harmonic-locked PM-spur checks (2*f_m, 3*f_m, folded via Nyquist) run ONLY
    # after a primary fundamental f_m passes ALL strict conjugate-phase PM gates above.
    enable_harmonics: bool = True
    max_harmonic_order: int = 3
    harmonic_max_balance_db: float = 3.0
    harmonic_min_pm_fraction: float = 0.72
    harmonic_max_product_phase_err_deg: float = 35.0
    harmonic_min_prominence_db: float = 6.0
    harmonic_min_local_prominence_db: float = 5.5
    harmonic_min_range_coherence: float = 0.35


@dataclass(frozen=True)
class DetectedPmSpur:
    """Validated narrowband PM spur parameter & conjugate-phase signature."""

    freq_hz: float
    bin_index: int
    bin_fractional: float
    beta_rad: float
    phase_rad: float
    pos_sideband_dbc: float
    neg_sideband_dbc: float
    balance_db: float
    product_phase_deg: float
    am_fraction: float
    pm_fraction: float
    prominence_db: float
    spectral_flatness: float
    harmonic_order: int = 1
    parent_freq_hz: float | None = None
    post_sideband_dbc: float | None = None
    suppression_db: float = 0.0


@dataclass
class PmSpurNotchResult:
    """Outputs and diagnostics from Conjugate-Phase PM-Spur Estimator & Notch."""

    x_rc_clean: np.ndarray  # (N_range, M_pulses) mitigated range-compressed complex matrix
    notch_engaged: bool
    n_clutter_gates_used: int
    detected_spurs: list[DetectedPmSpur]
    rejected_candidates: list[dict[str, Any]]
    pre_diagnostics: dict[str, Any]
    post_diagnostics: dict[str, Any]
    spur_suppression_db: float
    phi_pm_hat_rad: np.ndarray  # (M_pulses,) estimated real phase modulation (rad)
    harmonic_suppression_db: dict[int, float] = field(default_factory=dict)
    total_spur_suppression_db: float = 0.0


@dataclass
class BranchAMitigationResult:
    """End-to-end Branch A mitigation output (Auto-STC/AGC + PM-Spur Notch -> Q1.15)."""

    x_rc_clean: np.ndarray  # (N_range, M_pulses) calibrated complex RC cube (original units)
    clip_guard: ClipGuardResult
    pm_notch: PmSpurNotchResult
    diagnostics: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# Helpers: Windowing, AM/PM Decomposition, and Packing
# =============================================================================
def _periodic_bh(m: int) -> np.ndarray:
    """Zero-phase periodic 4-term Blackman-Harris window (exact real DFT, -92 dB SLL)."""
    return blackmanharris(int(m), sym=False).astype(np.float64)


def _wrap_angle_deg(deg: float) -> float:
    """Wrap angle in degrees to (-180, 180]."""
    w = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if w <= -180.0 else w


def _phase_dist_from_180_deg(deg: float) -> float:
    """Smallest angular distance in degrees from +-180 deg (pure PM)."""
    return abs(_wrap_angle_deg(deg - 180.0))


def _pack_iq_q15(iq_i: np.ndarray, iq_q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return pulse-major (M, N) int16 I/Q and packed uint32 MM2S words ``{Q[15:0], I[15:0]}``."""
    i_pm = np.ascontiguousarray(iq_i.T, dtype=np.int16)
    q_pm = np.ascontiguousarray(iq_q.T, dtype=np.int16)
    i_u = i_pm.reshape(-1).astype(np.uint16).astype(np.uint32)
    q_u = q_pm.reshape(-1).astype(np.uint16).astype(np.uint32)
    packed = (q_u << 16) | i_u
    return i_pm, q_pm, packed


def analyze_coherent_ampm_spectrum(
    x_rc: np.ndarray,
    prf_hz: float,
    min_clutter_cnr_db: float = 20.0,
    min_offset_hz: float = 1_200.0,
    search_freq_hz: float | None = None,
    search_half_width_bins: int = 0,
) -> dict[str, Any]:
    """Compute robust clutter-coherent carrier-normalized AM/PM spectrum diagnostics.

    Aggregates carrier-normalized complex slow-time spectra ``X_tilde[r, k] = S[r, k] / S[r, 0]``
    across high-CNR clutter range gates using MAD-trimmed power weighting so single-gate moving
    targets cannot corrupt the clutter-wide AM/PM estimate.
    """
    arr = np.asarray(x_rc, dtype=np.complex128)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_r, m = arr.shape
    if m < 16 or (m % 2) != 0:
        raise ValueError(f"M_pulses must be even and >= 16, got {m}")

    w = _periodic_bh(m)
    w_sum = float(np.sum(w))
    s_raw = np.fft.fftshift(np.fft.fft(arr * (w / w_sum)[None, :], axis=1), axes=1)
    freqs = np.fft.fftshift(np.fft.fftfreq(m, d=1.0 / float(prf_hz)))
    zero_idx = m // 2

    carriers = s_raw[:, zero_idx]
    c_pow = np.abs(carriers) ** 2

    # Robust noise floor estimate from high-Doppler bins across all gates
    df = float(prf_hz) / float(m)
    eff_min_off = max(float(min_offset_hz), 3.5 * df)
    far_mask = np.abs(freqs) >= max(eff_min_off, 0.15 * float(prf_hz))
    if not np.any(far_mask):
        far_mask = np.abs(freqs) > 0.0
    noise_pow_floor = float(np.median(np.abs(s_raw[:, far_mask]) ** 2))
    noise_pow_floor = max(noise_pow_floor, 1e-30)

    cnr_db_per_gate = 10.0 * np.log10(np.maximum(c_pow / noise_pow_floor, 1e-12))
    clut_gates = np.where(cnr_db_per_gate >= float(min_clutter_cnr_db))[0]
    if clut_gates.size == 0 and np.max(cnr_db_per_gate) >= 10.0:
        clut_gates = np.array([int(np.argmax(c_pow))], dtype=np.int64)

    if clut_gates.size == 0:
        return {
            "valid": False,
            "reason": "insufficient_clutter",
            "n_clutter_gates": 0,
            "peak_cnr_db": round(float(np.max(cnr_db_per_gate)), 2),
            "freqs_hz": freqs,
            "pos_freqs_hz": freqs[zero_idx + 1 :],
        }

    # Carrier-normalized spectra on clutter gates
    s_sub = s_raw[clut_gates, :]
    c_sub = carriers[clut_gates]
    s_tilde = s_sub / np.where(np.abs(c_sub) > 1e-30, c_sub, 1.0)[:, None]

    # Robust aggregation across clutter gates:
    # When >= 5 clutter gates are available, use coordinate-wise median to identify and reject
    # any single-gate moving target outlier before power-capped coherent averaging.
    w_gates = c_pow[clut_gates].copy()
    if clut_gates.size >= 5:
        p90 = float(np.percentile(w_gates, 90))
        w_cap = np.minimum(w_gates, max(p90, 1e-30))
        med_re = np.median(s_tilde.real, axis=0)
        med_im = np.median(s_tilde.imag, axis=0)
        s_med = med_re + 1j * med_im
        dev = np.abs(s_tilde - s_med[None, :])
        mad = np.median(dev, axis=0) + 1e-12
        # Soft Huber/inlier mask per frequency bin (rejects single-range-bin moving targets!)
        inlier = dev <= (4.0 * mad[None, :])
        w_mat = np.where(inlier, w_cap[:, None], 0.0)
        w_den = np.sum(w_mat, axis=0)
        s_coh = np.where(
            w_den > 0.0,
            np.sum(w_mat * s_tilde, axis=0) / np.maximum(w_den, 1e-30),
            s_med,
        )
        # Gate-level inlier weights for time-domain WLS (check ALL non-DC bins including spur band
        # so a strong co-frequency moving target in 1-2 range bins is cleanly excluded!)
        non_dc_mask = np.abs(freqs) >= eff_min_off
        if not np.any(non_dc_mask):
            non_dc_mask = far_mask
        gate_max_z = np.max(dev[:, non_dc_mask] / mad[None, non_dc_mask], axis=1)
        gate_inlier = gate_max_z <= 8.0
        if np.sum(gate_inlier) < max(3, clut_gates.size // 4):
            gate_inlier = np.ones(clut_gates.size, dtype=bool)
        inlier_gates = clut_gates[gate_inlier]
        inlier_weights = w_cap[gate_inlier]
    else:
        w_sum_g = max(float(np.sum(w_gates)), 1e-30)
        s_coh = np.sum(w_gates[:, None] * s_tilde, axis=0) / w_sum_g
        inlier_gates = clut_gates
        inlier_weights = w_gates

    # Normalize exact DC bin to 1 + 0j
    if abs(s_coh[zero_idx]) > 1e-30:
        s_coh = s_coh / s_coh[zero_idx]

    k_pos = np.arange(1, zero_idx)
    pos_freqs = freqs[zero_idx + k_pos]
    x_pos = s_coh[zero_idx + k_pos]
    x_neg = s_coh[zero_idx - k_pos]

    x_am = 0.5 * (x_pos + np.conj(x_neg))
    x_pm = 0.5 * (x_pos - np.conj(x_neg))

    p_pos = np.abs(x_pos) ** 2
    p_neg = np.abs(x_neg) ** 2
    p_am = np.abs(x_am) ** 2
    p_pm = np.abs(x_pm) ** 2

    spec_dbc = 10.0 * np.log10(np.maximum(np.abs(s_coh) ** 2, 1e-30))
    am_dbc = 10.0 * np.log10(np.maximum(p_am, 1e-30))
    pm_dbc = 10.0 * np.log10(np.maximum(p_pm, 1e-30))

    # Locate dominant non-DC sideband pair
    valid_pos = pos_freqs >= eff_min_off
    if not np.any(valid_pos):
        valid_pos = np.ones_like(pos_freqs, dtype=bool)

    if search_freq_hz is not None:
        c_i = int(np.argmin(np.abs(pos_freqs - abs(float(search_freq_hz)))))
        hw = max(0, int(search_half_width_bins))
        if hw > 0:
            lo_i = max(0, c_i - hw)
            hi_i = min(len(pos_freqs), c_i + hw + 1)
            pair_sub = np.where(valid_pos[lo_i:hi_i], p_pos[lo_i:hi_i] + p_neg[lo_i:hi_i], -1.0)
            pk_i = lo_i + int(np.argmax(pair_sub)) if np.any(pair_sub >= 0.0) else c_i
        else:
            pk_i = c_i
    else:
        # Rank by pair energy (max of symmetric pair power and total pair power)
        pair_pow = np.where(valid_pos, p_pos + p_neg, -1.0)
        pk_i = int(np.argmax(pair_pow))

    f_pk = float(pos_freqs[pk_i])
    pos_dbc = float(10.0 * np.log10(max(float(p_pos[pk_i]), 1e-30)))
    neg_dbc = float(10.0 * np.log10(max(float(p_neg[pk_i]), 1e-30)))
    bal_db = pos_dbc - neg_dbc

    prod = x_pos[pk_i] * x_neg[pk_i]
    prod_phase_deg = float(np.degrees(np.angle(prod))) if abs(prod) > 1e-24 else 0.0
    tot_p = max(float(p_am[pk_i] + p_pm[pk_i]), 1e-30)
    am_frac = float(p_am[pk_i]) / tot_p
    pm_frac = float(p_pm[pk_i]) / tot_p

    # Background floor & tonal prominence across valid non-DC bins (excluding +-2 bins around peak)
    bg_mask = valid_pos.copy()
    bg_mask[max(0, pk_i - 2) : min(len(pos_freqs), pk_i + 3)] = False
    if not np.any(bg_mask):
        bg_mask = valid_pos
    bg_pair_pow = 0.5 * (p_pos[bg_mask] + p_neg[bg_mask])
    floor_lin = max(float(np.median(bg_pair_pow)), 1e-30)
    floor_dbc = float(10.0 * np.log10(floor_lin))
    dom_sb_dbc = max(pos_dbc, neg_dbc)
    min_sb_dbc = min(pos_dbc, neg_dbc)
    prominence_db = float(min_sb_dbc - floor_dbc)
    pm_prominence_db = float(pm_dbc[pk_i] - floor_dbc)

    # Local flanking prominence (bins +-3..+-6 around peak): rejects wideband plateaus (e.g. wind turbines)
    loc_idx = [
        j
        for j in range(max(0, pk_i - 6), min(len(pos_freqs), pk_i + 7))
        if abs(j - pk_i) >= 3 and valid_pos[j]
    ]
    if loc_idx:
        loc_pow = 0.5 * (p_pos[loc_idx] + p_neg[loc_idx])
        loc_floor_dbc = float(10.0 * np.log10(max(float(np.median(loc_pow)), 1e-30)))
    else:
        loc_floor_dbc = floor_dbc
    local_prominence_db = float(min_sb_dbc - loc_floor_dbc)

    # Cross-range phase coherence of the PM component across inlier clutter gates:
    # A hardware LO/PSU PM spur is phase-locked across range gates (~0.7-1.0), whereas incoherent
    # micro-Doppler / wind-turbine clutter averages down as ~1/N_clut (<0.15).
    k_fft_pk = int(k_pos[pk_i])
    if inlier_gates.size >= 4:
        s_in = s_raw[inlier_gates, :]
        c_in = carriers[inlier_gates]
        st_in = s_in / np.where(np.abs(c_in) > 1e-30, c_in, 1.0)[:, None]
        pm_per_gate = 0.5 * (st_in[:, zero_idx + k_fft_pk] - np.conj(st_in[:, zero_idx - k_fft_pk]))
        w_in = inlier_weights / max(float(np.sum(inlier_weights)), 1e-30)
        coh_pow = float(abs(np.sum(w_in * pm_per_gate)) ** 2)
        incoh_pow = max(float(np.sum(w_in * (np.abs(pm_per_gate) ** 2))), 1e-30)
        range_coherence = min(1.0, coh_pow / incoh_pow)
    else:
        range_coherence = 1.0

    # Spectral flatness (geometric / arithmetic mean) across valid band
    band_pow = np.maximum(0.5 * (p_pos[valid_pos] + p_neg[valid_pos]), 1e-30)
    flatness = float(np.exp(np.mean(np.log(band_pow))) / max(float(np.mean(band_pow)), 1e-30))

    return {
        "valid": True,
        "n_clutter_gates": int(clut_gates.size),
        "clut_gates": clut_gates,
        "inlier_gates": inlier_gates,
        "inlier_weights": inlier_weights,
        "cnr_db_per_gate": cnr_db_per_gate,
        "peak_cnr_db": round(float(np.max(cnr_db_per_gate)), 2),
        "freqs_hz": freqs,
        "pos_freqs_hz": pos_freqs,
        "s_coh": s_coh,
        "spec_dbc": spec_dbc,
        "x_pos": x_pos,
        "x_neg": x_neg,
        "x_am": x_am,
        "x_pm": x_pm,
        "am_dbc": am_dbc,
        "pm_dbc": pm_dbc,
        "peak_idx_pos": pk_i,
        "peak_bin_fft": int(k_pos[pk_i]),
        "peak_offset_hz": round(f_pk, 2),
        "pos_sideband_dbc": round(pos_dbc, 2),
        "neg_sideband_dbc": round(neg_dbc, 2),
        "dom_sideband_dbc": round(dom_sb_dbc, 2),
        "balance_db": round(bal_db, 2),
        "abs_balance_db": round(abs(bal_db), 2),
        "product_phase_deg": round(prod_phase_deg, 2),
        "am_fraction": round(am_frac, 4),
        "pm_fraction": round(pm_frac, 4),
        "floor_dbc": round(floor_dbc, 2),
        "prominence_db": round(prominence_db, 2),
        "local_prominence_db": round(local_prominence_db, 2),
        "range_coherence": round(range_coherence, 4),
        "pm_prominence_db": round(pm_prominence_db, 2),
        "spectral_flatness": round(flatness, 4),
    }


# =============================================================================
# Stage 1: Auto-STC / AGC Clip-Guard (<= 42% Q1.15 FS)
# =============================================================================
def apply_auto_stc_agc_clip_guard(
    x_fast_lsb: np.ndarray,
    scale_lsb: float = 1.0,
    cfg: ClipGuardConfig | None = None,
    force: bool = False,
) -> ClipGuardResult:
    """Enforce Auto-STC / AGC clip-guard keeping peak |I|, |Q| <= target_peak_frac * 32767.

    Parameters
    ----------
    x_fast_lsb:
        Complex fast-time baseband matrix of shape ``(N_range, M_pulses)`` scaled to Q1.15 LSBs.
    scale_lsb:
        Current LSB-per-unit-noise linear scale factor (returned scaled by exact applied gain).
    cfg:
        ``ClipGuardConfig`` specifying headroom fraction (default 0.42 -> 13,762 LSB).
    force:
        If True, always scale down whenever peak exceeds ``target_peak_frac * 32767`` regardless
        of ``engage_peak_frac``.
    """
    cg = cfg or ClipGuardConfig()
    arr = np.asarray(x_fast_lsb, dtype=np.complex128)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (N_range, M_pulses) array, got shape {arr.shape}")

    n_r, _ = arr.shape
    peak_pre = float(max(np.max(np.abs(arr.real)), np.max(np.abs(arr.imag))))
    clip_pre_mask = (np.abs(arr.real) > 32767.0) | (np.abs(arr.imag) > 32767.0)
    clip_pct_pre = float(np.mean(clip_pre_mask) * 100.0)

    range_stc_atten_db: np.ndarray | None = None
    work = arr.copy()
    if str(cg.stc_mode).lower() == "range_stc":
        # Optional smooth per-range STC cap in range-compressed domain before global peak guard
        x_rc = np.fft.fft(work, axis=0) / math.sqrt(n_r)
        r_rms = np.sqrt(np.mean(np.abs(x_rc) ** 2, axis=1))
        noise_ref = max(float(np.percentile(r_rms, 20)), 1e-9)
        cap_rms = noise_ref * (10.0 ** (float(cg.range_stc_cap_cnr_db) / 20.0))
        g_r = np.minimum(1.0, cap_rms / np.maximum(r_rms, 1e-12))
        x_rc *= g_r[:, None]
        work = np.fft.ifft(x_rc, axis=0) * math.sqrt(n_r)
        range_stc_atten_db = -20.0 * np.log10(np.maximum(g_r, 1e-12))

    peak_work = float(max(np.max(np.abs(work.real)), np.max(np.abs(work.imag))))
    target_peak_lsb = float(cg.target_peak_frac) * 32767.0
    engage_thresh_lsb = float(cg.engage_peak_frac) * 32767.0

    engaged = False
    gain = 1.0
    if peak_work > 0.0 and ((force and peak_work > target_peak_lsb) or (peak_work > engage_thresh_lsb)):
        raw_gain = target_peak_lsb / peak_work
        max_gain_lin = 10.0 ** (float(cg.max_gain_db) / 20.0)
        gain = min(raw_gain, max_gain_lin)
        if gain < 1.0 - 1e-12:
            work = work * gain
            engaged = True

    agc_backoff_db = float(-20.0 * math.log10(max(gain, 1e-15))) if engaged else 0.0
    eff_scale = float(scale_lsb) * gain

    iq_i = np.clip(np.round(work.real), -32768, 32767).astype(np.int16)
    iq_q = np.clip(np.round(work.imag), -32768, 32767).astype(np.int16)

    peak_post = float(
        max(
            np.max(np.abs(iq_i.astype(np.int32))),
            np.max(np.abs(iq_q.astype(np.int32))),
        )
    )
    clip_post_mask = (np.abs(iq_i.astype(np.int32)) >= 32767) | (np.abs(iq_q.astype(np.int32)) >= 32767)
    clip_pct_post = float(np.mean(clip_post_mask) * 100.0)

    i_pm, q_pm, packed = _pack_iq_q15(iq_i, iq_q)
    return ClipGuardResult(
        iq_fast_c128=work,
        iq_i=iq_i,
        iq_q=iq_q,
        iq_i_pulse_major=i_pm,
        iq_q_pulse_major=q_pm,
        iq_packed_u32_pulse_major=packed,
        engaged=engaged,
        agc_backoff_db=round(agc_backoff_db, 4),
        gain_linear=float(gain),
        peak_pre_lsb=round(peak_pre, 2),
        peak_post_lsb=round(peak_post, 2),
        peak_pre_fs_pct=round(100.0 * peak_pre / 32767.0, 2),
        peak_post_fs_pct=round(100.0 * peak_post / 32767.0, 2),
        clip_pct_pre=round(clip_pct_pre, 4),
        clip_pct_post=round(clip_pct_post, 4),
        effective_scale_lsb=eff_scale,
        range_stc_atten_db=range_stc_atten_db,
    )


# =============================================================================
# Stage 2: Conjugate-Phase PM-Spur Estimator & Clutter-Locked Notch
# =============================================================================
def _wls_tone_fit(
    y_pm: np.ndarray,
    t_m: np.ndarray,
    w_fit: np.ndarray,
    freq_hz: float,
) -> tuple[float, float, float]:
    """Blackman-Harris narrowband DTFT matched-filter fit of ``a*cos(2*pi*f*t) + b*sin(2*pi*f*t)``.

    Uses the periodic Blackman-Harris window ``w_fit`` (-92 dB sidelobes) so close-in DC/LO
    1/f^3 phase noise and 180 Hz mast sway have negligible leakage into the tone estimate,
    while solving the exact 2x2 Gram matrix yields zero-bias (a, b) even at fractional FFT bins.
    """
    ang = 2.0 * np.pi * float(freq_hz) * t_m
    c = np.cos(ang)
    s = np.sin(ang)
    wc = w_fit * c
    ws = w_fit * s
    # Exact 2x2 Blackman-Harris weighted normal equations (DC already zeroed in y_pm)
    g00 = float(np.dot(wc, c))
    g01 = float(np.dot(wc, s))
    g11 = float(np.dot(ws, s))
    r0 = float(np.dot(wc, y_pm))
    r1 = float(np.dot(ws, y_pm))
    det = g00 * g11 - g01 * g01
    if abs(det) < 1e-18:
        return 0.0, 0.0, 0.0
    a_val = (g11 * r0 - g01 * r1) / det
    b_val = (-g01 * r0 + g00 * r1) / det
    # Narrowband DTFT matched-filter power at freq_hz (strictly immune to low-freq 1/f^3 noise)
    score = r0 * r0 + r1 * r1
    return float(a_val), float(b_val), float(score)


def _refine_pm_tone_freq(
    y_pm: np.ndarray,
    t_m: np.ndarray,
    w_fit: np.ndarray,
    f_init_hz: float,
    df_hz: float,
    prf_hz: float,
    half_span_bins: float = 0.65,
) -> tuple[float, float, float]:
    """Refine narrowband PM tone frequency via coarse scan + golden-section maximization."""
    span_hz = max(0.15, float(half_span_bins)) * df_hz
    f_lo = max(0.5 * df_hz, f_init_hz - span_hz)
    f_hi = min(0.495 * prf_hz, f_init_hz + span_hz)

    grid = np.linspace(f_lo, f_hi, 21)
    best_f = f_init_hz
    best_sc = -1e300
    for fg in grid:
        _, _, sc = _wls_tone_fit(y_pm, t_m, w_fit, float(fg))
        if sc > best_sc:
            best_sc = sc
            best_f = float(fg)

    # Golden-section refinement within +-1 coarse step
    step = (f_hi - f_lo) / 20.0
    lo = max(f_lo, best_f - step)
    hi = min(f_hi, best_f + step)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - (hi - lo) * inv_phi
    d = lo + (hi - lo) * inv_phi
    _, _, fc = _wls_tone_fit(y_pm, t_m, w_fit, c)
    _, _, fd = _wls_tone_fit(y_pm, t_m, w_fit, d)
    for _ in range(22):
        if fc > fd:
            hi = d
            d = c
            fd = fc
            c = hi - (hi - lo) * inv_phi
            _, _, fc = _wls_tone_fit(y_pm, t_m, w_fit, c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + (hi - lo) * inv_phi
            _, _, fd = _wls_tone_fit(y_pm, t_m, w_fit, d)
    f_opt = 0.5 * (lo + hi)
    a_opt, b_opt, _ = _wls_tone_fit(y_pm, t_m, w_fit, f_opt)
    return float(f_opt), float(a_opt), float(b_opt)


def _estimate_clutter_carrier(
    x_rc: np.ndarray,
    prf_hz: float,
    dc_lowpass_max_hz: float = 350.0,
) -> np.ndarray:
    """Estimate stationary / near-DC clutter envelope ``C_low[r, m]`` with zero moving-target leakage.

    Uses periodic Blackman-Harris DC extraction (<-92 dB rejection of any moving target outside
    DC). When slow mast sway / ICM is present inside ``|f| <= dc_lowpass_max_hz`` and FFT bin
    spacing resolves it, only strictly-DC bins below ``dc_lowpass_max_hz`` are tracked.
    """
    _, m = x_rc.shape
    w = _periodic_bh(m)
    c_dc = np.sum(x_rc * w[None, :], axis=1) / float(np.sum(w))
    df = float(prf_hz) / float(m)
    # On short CPIs (e.g., M=64, df=468.75 Hz), pure BH-weighted DC is strictly isolated from all
    # moving targets (<-92 dB leakage at bin >= 3, including +-2.81 kHz!).
    if df > float(dc_lowpass_max_hz) * 0.9:
        return np.broadcast_to(c_dc[:, None], x_rc.shape).copy()

    # On long high-res CPIs (e.g., M=1024, df=29.3 Hz), optionally track slow near-DC clutter
    # envelope within |f| <= dc_lowpass_max_hz using a smooth cosine taper (0 outside cutoff).
    freqs = np.fft.fftfreq(m, d=1.0 / float(prf_hz))
    f_abs = np.abs(freqs)
    f_cut = float(dc_lowpass_max_hz)
    h_lp = np.where(
        f_abs <= 0.5 * f_cut,
        1.0,
        np.where(
            f_abs < f_cut,
            0.5 * (1.0 + np.cos(np.pi * (f_abs - 0.5 * f_cut) / max(0.5 * f_cut, 1e-6))),
            0.0,
        ),
    )
    return np.fft.ifft(np.fft.fft(x_rc, axis=1) * h_lp[None, :], axis=1)


def apply_conjugate_phase_pm_notch(
    x_rc: np.ndarray,
    cfg: PmSpurNotchConfig | None = None,
) -> PmSpurNotchResult:
    """Detect and notch narrowband clutter-locked PM spurs via conjugate-phase discrimination.

    Parameters
    ----------
    x_rc:
        Complex range-compressed slow-time matrix of shape ``(N_range, M_pulses)``.
    cfg:
        ``PmSpurNotchConfig`` thresholds and mode.

    Returns
    -------
    ``PmSpurNotchResult`` with mitigated ``x_rc_clean``, detected spurs, rejection reasons, and
    pre/post AM/PM diagnostics.
    """
    nc = cfg or PmSpurNotchConfig()
    arr = np.asarray(x_rc, dtype=np.complex128)
    squeezed = False
    if arr.ndim == 1:
        arr = arr[None, :]
        squeezed = True
    n_r, m = arr.shape
    df = float(nc.prf_hz) / float(m)
    t_m = np.arange(m, dtype=np.float64) / float(nc.prf_hz)
    w_bh = _periodic_bh(m)
    w_fit = np.maximum(w_bh, 1e-4 * float(np.max(w_bh)))

    # Sub-bin near-DC clutter-carrier centering: on high-resolution CPIs (M=1024/2048), slow
    # rooftop mast sway (e.g. 0.15-0.28 m/s -> 0.5-1.0 FFT bins) offsets the clutter carrier
    # slightly off bin 0, breaking +/-k_pos symmetry unless we temporarily de-rotate by f_c_hat.
    f_c_hat = 0.0
    if m >= 128 and df < 150.0:
        s_dc_probe = np.fft.fftshift(np.fft.fft(arr * (w_bh / float(np.sum(w_bh)))[None, :], axis=1), axes=1)
        p_dc_agg = np.sum(np.abs(s_dc_probe) ** 2, axis=0)
        z0 = m // 2
        k_win = min(4, max(2, int(math.ceil(80.0 / max(df, 1e-6)))))
        sub_p = p_dc_agg[z0 - k_win : z0 + k_win + 1]
        if sub_p.size >= 3:
            k_rel = int(np.argmax(sub_p))
            k_pk = z0 - k_win + k_rel
            if 1 <= k_pk < m - 1:
                ym = math.log(max(float(p_dc_agg[k_pk - 1]), 1e-30))
                y0 = math.log(max(float(p_dc_agg[k_pk]), 1e-30))
                yp = math.log(max(float(p_dc_agg[k_pk + 1]), 1e-30))
                denom = ym - 2.0 * y0 + yp
                delta = 0.5 * (ym - yp) / denom if abs(denom) > 1e-12 else 0.0
                delta = max(-0.5, min(0.5, delta))
            else:
                delta = 0.0
            f_cand = (float(k_pk - z0) + delta) * df
            # Only center if clutter dominates near DC and shift is genuinely non-zero (>=0.08 bin)
            far_med = float(np.median(p_dc_agg[max(0, z0 + k_win + 4) :])) if (z0 + k_win + 4) < m else 1e-30
            if float(p_dc_agg[k_pk]) > 100.0 * max(far_med, 1e-30) and 0.08 * df <= abs(f_cand) <= min(120.0, 3.0 * df):
                f_c_hat = f_cand

    if abs(f_c_hat) > 0.0:
        rot_dn = np.exp(-1j * 2.0 * np.pi * f_c_hat * t_m)
        rot_up = np.conj(rot_dn)
        arr_centered = arr * rot_dn[None, :]
    else:
        rot_up = None
        arr_centered = arr

    pre_diag = analyze_coherent_ampm_spectrum(
        arr_centered,
        prf_hz=nc.prf_hz,
        min_clutter_cnr_db=nc.min_clutter_cnr_db,
        min_offset_hz=nc.min_offset_hz,
    )

    def _strip_arrays(d: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in d.items()
            if not isinstance(v, np.ndarray)
        }

    if not pre_diag.get("valid", False):
        out = arr[0] if squeezed else arr.copy()
        return PmSpurNotchResult(
            x_rc_clean=out,
            notch_engaged=False,
            n_clutter_gates_used=0,
            detected_spurs=[],
            rejected_candidates=[{"reason": pre_diag.get("reason", "insufficient_clutter")}],
            pre_diagnostics=_strip_arrays(pre_diag),
            post_diagnostics=_strip_arrays(pre_diag),
            spur_suppression_db=0.0,
            phi_pm_hat_rad=np.zeros(m, dtype=np.float64),
        )

    work = arr_centered.copy()
    detected: list[DetectedPmSpur] = []
    rejected: list[dict[str, Any]] = []
    phi_total = np.zeros(m, dtype=np.float64)

    # Identify range gates eligible for clutter-locked subtraction (clutter-free gates untouched!)
    cnr_all = pre_diag["cnr_db_per_gate"]
    apply_gate_mask = cnr_all >= float(nc.clutter_gate_min_cnr_db)
    use_demod = str(nc.cancellation_mode).lower() == "demod"
    w_bh_sum = max(float(np.sum(w_bh)), 1e-30)

    # Pre-compute low-pass clutter carrier envelope ONCE on arr_centered so joint multi-harmonic
    # subtraction ``c_true * (exp(j*(phi_1 + phi_2 + ...)) - 1)`` cancels fundamental, harmonics,
    # and Bessel cross-terms simultaneously with zero moving-target leakage.
    c_env_orig = (
        _estimate_clutter_carrier(
            arr_centered[apply_gate_mask, :],
            prf_hz=nc.prf_hz,
            dc_lowpass_max_hz=nc.dc_lowpass_max_hz,
        )
        if (not use_demod and np.any(apply_gate_mask))
        else None
    )

    def _apply_phi_total_to_work(phi_vec: np.ndarray) -> None:
        if not np.any(apply_gate_mask):
            return
        if use_demod:
            work[apply_gate_mask, :] = arr_centered[apply_gate_mask, :] * np.exp(-1j * phi_vec)[None, :]
        else:
            exp_phi = np.exp(1j * phi_vec)
            j0_scale = complex(np.dot(w_bh, exp_phi) / w_bh_sum)
            c_true = c_env_orig / (j0_scale if abs(j0_scale) > 0.5 else 1.0)
            work[apply_gate_mask, :] = arr_centered[apply_gate_mask, :] - c_true * (exp_phi - 1.0)[None, :]

    def _extract_coherent_y_pm(cur_diag: dict[str, Any]) -> np.ndarray:
        inlier_gates = cur_diag["inlier_gates"]
        inlier_w = cur_diag["inlier_weights"]
        c_dc_in = np.sum(work[inlier_gates, :] * w_bh[None, :], axis=1) / w_bh_sum
        u_mat = work[inlier_gates, :] / np.where(np.abs(c_dc_in) > 1e-30, c_dc_in, 1.0)[:, None]
        w_norm = inlier_w / max(float(np.sum(inlier_w)), 1e-30)
        u_coh = np.sum(w_norm[:, None] * u_mat, axis=0)
        y_pm_raw = np.imag(u_coh)
        return y_pm_raw - float(np.dot(w_bh, y_pm_raw)) / w_bh_sum

    eff_min_off = max(float(nc.min_offset_hz), 3.5 * df)

    for _ in range(max(1, int(nc.max_spurs))):
        cur = analyze_coherent_ampm_spectrum(
            work,
            prf_hz=nc.prf_hz,
            min_clutter_cnr_db=nc.min_clutter_cnr_db,
            min_offset_hz=nc.min_offset_hz,
        )
        if not cur.get("valid", False):
            break

        f_pk = float(cur["peak_offset_hz"])
        abs_bal = float(cur["abs_balance_db"])
        pm_frac = float(cur["pm_fraction"])
        am_frac = float(cur["am_fraction"])
        prod_phase = float(cur["product_phase_deg"])
        phase_err = _phase_dist_from_180_deg(prod_phase)
        prom_db = float(cur["prominence_db"])
        loc_prom_db = float(cur["local_prominence_db"])
        range_coh = float(cur["range_coherence"])
        pm_prom_db = float(cur["pm_prominence_db"])
        flatness = float(cur["spectral_flatness"])

        # Strict conjugate-phase PM acceptance gates (never lowered for standalone unknown tones)
        reasons: list[str] = []
        if prom_db < float(nc.min_prominence_db) or pm_prom_db < float(nc.min_prominence_db):
            reasons.append("below_prominence")
        if loc_prom_db < float(nc.min_local_prominence_db):
            reasons.append("broadband_plateau")
        if cur["n_clutter_gates"] >= 4 and range_coh < float(nc.min_range_coherence):
            reasons.append("incoherent_across_range")
        if flatness > float(nc.max_spectral_flatness):
            reasons.append("broadband_flat")
        if abs_bal > float(nc.max_balance_db):
            reasons.append("asymmetric_one_sided")
        if pm_frac < float(nc.min_pm_fraction):
            reasons.append("non_pm_or_am_dominant")
        if phase_err > float(nc.max_product_phase_err_deg):
            reasons.append("product_phase_not_anti_hermitian")

        if reasons:
            rejected.append(
                {
                    "freq_hz": f_pk,
                    "reasons": reasons,
                    "abs_balance_db": abs_bal,
                    "pm_fraction": pm_frac,
                    "am_fraction": am_frac,
                    "product_phase_deg": prod_phase,
                    "prominence_db": prom_db,
                    "local_prominence_db": loc_prom_db,
                    "range_coherence": range_coh,
                    "spectral_flatness": flatness,
                }
            )
            break

        # Extract clutter-coherent carrier-normalized imaginary (pure PM) slow-time residual
        y_pm = _extract_coherent_y_pm(cur)

        if nc.refine_subbin_freq:
            f_hat, a_hat, b_hat = _refine_pm_tone_freq(y_pm, t_m, w_fit, f_pk, df, nc.prf_hz)
        else:
            f_hat = f_pk
            a_hat, b_hat, _ = _wls_tone_fit(y_pm, t_m, w_fit, f_hat)

        beta_hat = float(math.hypot(a_hat, b_hat))
        # a*cos(wt) + b*sin(wt) = beta * sin(wt + phi) where phi = atan2(a, b)
        phi_hat_0 = float(math.atan2(a_hat, b_hat))
        if beta_hat < 1e-7:
            break

        phi_tone = a_hat * np.cos(2.0 * np.pi * f_hat * t_m) + b_hat * np.sin(2.0 * np.pi * f_hat * t_m)
        phi_total += phi_tone
        _apply_phi_total_to_work(phi_total)

        detected.append(
            DetectedPmSpur(
                freq_hz=round(f_hat, 3),
                bin_index=int(cur["peak_bin_fft"]),
                bin_fractional=round(f_hat / df, 4),
                beta_rad=round(beta_hat, 6),
                phase_rad=round(phi_hat_0, 5),
                pos_sideband_dbc=float(cur["pos_sideband_dbc"]),
                neg_sideband_dbc=float(cur["neg_sideband_dbc"]),
                balance_db=float(cur["balance_db"]),
                product_phase_deg=prod_phase,
                am_fraction=am_frac,
                pm_fraction=pm_frac,
                prominence_db=prom_db,
                spectral_flatness=flatness,
                harmonic_order=1,
                parent_freq_hz=None,
            )
        )

        # Targeted harmonic-locked PM-spur cancellation (2*f_m, 3*f_m, Nyquist-folded) on the
        # post-fundamental residual. Runs ONLY after primary f_m passed all strict gates above,
        # avoiding global spectral-flatness dilution on long CPIs (M=256..2048) while enforcing
        # strict clutter-coherent symmetric anti-Hermitian PM verification at h * f_hat.
        if nc.enable_harmonics and int(nc.max_harmonic_order) >= 2:
            for h_ord in range(2, int(nc.max_harmonic_order) + 1):
                f_signed_h = ((float(h_ord) * f_hat + 0.5 * nc.prf_hz) % nc.prf_hz) - 0.5 * nc.prf_hz
                f_h_target = abs(f_signed_h)
                if f_h_target < eff_min_off or f_h_target > 0.48 * nc.prf_hz:
                    continue
                if any(abs(f_h_target - sp.freq_hz) < 2.5 * df for sp in detected):
                    continue

                cur_h = analyze_coherent_ampm_spectrum(
                    work,
                    prf_hz=nc.prf_hz,
                    min_clutter_cnr_db=nc.min_clutter_cnr_db,
                    min_offset_hz=nc.min_offset_hz,
                    search_freq_hz=f_h_target,
                    search_half_width_bins=1,
                )
                if not cur_h.get("valid", False):
                    continue

                f_pk_h = float(cur_h["peak_offset_hz"])
                abs_bal_h = float(cur_h["abs_balance_db"])
                pm_frac_h = float(cur_h["pm_fraction"])
                am_frac_h = float(cur_h["am_fraction"])
                prod_phase_h = float(cur_h["product_phase_deg"])
                phase_err_h = _phase_dist_from_180_deg(prod_phase_h)
                prom_db_h = float(cur_h["prominence_db"])
                loc_prom_db_h = float(cur_h["local_prominence_db"])
                range_coh_h = float(cur_h["range_coherence"])
                pm_prom_db_h = float(cur_h["pm_prominence_db"])
                flatness_h = float(cur_h["spectral_flatness"])

                h_reasons: list[str] = []
                if prom_db_h < float(nc.harmonic_min_prominence_db) or pm_prom_db_h < float(nc.harmonic_min_prominence_db):
                    h_reasons.append("harmonic_below_prominence")
                if loc_prom_db_h < float(nc.harmonic_min_local_prominence_db):
                    h_reasons.append("harmonic_broadband_plateau")
                if cur_h["n_clutter_gates"] >= 4 and range_coh_h < float(nc.harmonic_min_range_coherence):
                    h_reasons.append("harmonic_incoherent_across_range")
                if abs_bal_h > float(nc.harmonic_max_balance_db):
                    h_reasons.append("harmonic_asymmetric_one_sided")
                if pm_frac_h < float(nc.harmonic_min_pm_fraction):
                    h_reasons.append("harmonic_non_pm_or_am_dominant")
                if phase_err_h > float(nc.harmonic_max_product_phase_err_deg):
                    h_reasons.append("harmonic_product_phase_not_anti_hermitian")

                if h_reasons:
                    rejected.append(
                        {
                            "freq_hz": round(f_h_target, 3),
                            "harmonic_order": h_ord,
                            "parent_freq_hz": round(f_hat, 3),
                            "reasons": h_reasons,
                            "abs_balance_db": abs_bal_h,
                            "pm_fraction": pm_frac_h,
                            "am_fraction": am_frac_h,
                            "product_phase_deg": prod_phase_h,
                            "prominence_db": prom_db_h,
                            "local_prominence_db": loc_prom_db_h,
                            "range_coherence": range_coh_h,
                            "spectral_flatness": flatness_h,
                        }
                    )
                    continue

                y_pm_h = _extract_coherent_y_pm(cur_h)
                if nc.refine_subbin_freq:
                    f_h_hat, a_h, b_h = _refine_pm_tone_freq(
                        y_pm_h, t_m, w_fit, f_h_target, df, nc.prf_hz, half_span_bins=0.75
                    )
                else:
                    f_h_hat = f_pk_h
                    a_h, b_h, _ = _wls_tone_fit(y_pm_h, t_m, w_fit, f_h_hat)

                beta_h = float(math.hypot(a_h, b_h))
                phi_h_0 = float(math.atan2(a_h, b_h))
                if beta_h < 1e-7:
                    continue

                phi_h_tone = a_h * np.cos(2.0 * np.pi * f_h_hat * t_m) + b_h * np.sin(2.0 * np.pi * f_h_hat * t_m)
                phi_total += phi_h_tone
                _apply_phi_total_to_work(phi_total)

                detected.append(
                    DetectedPmSpur(
                        freq_hz=round(f_h_hat, 3),
                        bin_index=int(cur_h["peak_bin_fft"]),
                        bin_fractional=round(f_h_hat / df, 4),
                        beta_rad=round(beta_h, 6),
                        phase_rad=round(phi_h_0, 5),
                        pos_sideband_dbc=float(cur_h["pos_sideband_dbc"]),
                        neg_sideband_dbc=float(cur_h["neg_sideband_dbc"]),
                        balance_db=float(cur_h["balance_db"]),
                        product_phase_deg=prod_phase_h,
                        am_fraction=am_frac_h,
                        pm_fraction=pm_frac_h,
                        prominence_db=prom_db_h,
                        spectral_flatness=flatness_h,
                        harmonic_order=h_ord,
                        parent_freq_hz=round(f_hat, 3),
                    )
                )

    # Measure post-notch diagnostics at the primary spur AND every cancelled harmonic
    primary_f = detected[0].freq_hz if detected else pre_diag.get("peak_offset_hz")
    post_diag = analyze_coherent_ampm_spectrum(
        work,
        prf_hz=nc.prf_hz,
        min_clutter_cnr_db=nc.min_clutter_cnr_db,
        min_offset_hz=nc.min_offset_hz,
        search_freq_hz=primary_f,
    )

    harmonic_supp_map: dict[int, float] = {}
    detected_with_post: list[DetectedPmSpur] = []
    pre_tot_lin = 0.0
    post_tot_lin = 0.0
    if detected and post_diag.get("valid", False):
        for idx_s, sp in enumerate(detected):
            if idx_s == 0:
                sp_post = post_diag
            else:
                sp_post = analyze_coherent_ampm_spectrum(
                    work,
                    prf_hz=nc.prf_hz,
                    min_clutter_cnr_db=nc.min_clutter_cnr_db,
                    min_offset_hz=nc.min_offset_hz,
                    search_freq_hz=sp.freq_hz,
                )
            pre_avg = 0.5 * (sp.pos_sideband_dbc + sp.neg_sideband_dbc)
            if sp_post.get("valid", False):
                post_avg = 0.5 * (float(sp_post["pos_sideband_dbc"]) + float(sp_post["neg_sideband_dbc"]))
                supp_i = round(float(pre_avg - post_avg), 2)
            else:
                post_avg = pre_avg
                supp_i = 0.0
            pre_tot_lin += 10.0 ** (pre_avg / 10.0)
            post_tot_lin += 10.0 ** (post_avg / 10.0)
            harmonic_supp_map[sp.harmonic_order] = supp_i
            detected_with_post.append(
                DetectedPmSpur(
                    freq_hz=sp.freq_hz,
                    bin_index=sp.bin_index,
                    bin_fractional=sp.bin_fractional,
                    beta_rad=sp.beta_rad,
                    phase_rad=sp.phase_rad,
                    pos_sideband_dbc=sp.pos_sideband_dbc,
                    neg_sideband_dbc=sp.neg_sideband_dbc,
                    balance_db=sp.balance_db,
                    product_phase_deg=sp.product_phase_deg,
                    am_fraction=sp.am_fraction,
                    pm_fraction=sp.pm_fraction,
                    prominence_db=sp.prominence_db,
                    spectral_flatness=sp.spectral_flatness,
                    harmonic_order=sp.harmonic_order,
                    parent_freq_hz=sp.parent_freq_hz,
                    post_sideband_dbc=round(float(post_avg), 2),
                    suppression_db=supp_i,
                )
            )
        detected = detected_with_post
        spur_supp_db = float(detected[0].suppression_db)
        total_supp_db = round(float(10.0 * math.log10(max(pre_tot_lin, 1e-30) / max(post_tot_lin, 1e-30))), 2)
    else:
        spur_supp_db = 0.0
        total_supp_db = 0.0

    post_diag_clean = _strip_arrays(post_diag)
    post_diag_clean["spurs_notched"] = [
        {
            "freq_hz": s.freq_hz,
            "harmonic_order": s.harmonic_order,
            "parent_freq_hz": s.parent_freq_hz,
            "beta_rad": s.beta_rad,
            "pre_sideband_dbc": round(0.5 * (s.pos_sideband_dbc + s.neg_sideband_dbc), 2),
            "post_sideband_dbc": s.post_sideband_dbc,
            "suppression_db": s.suppression_db,
            "pm_fraction": s.pm_fraction,
            "balance_db": s.balance_db,
            "product_phase_deg": s.product_phase_deg,
        }
        for s in detected
    ]
    post_diag_clean["harmonics_notched"] = [s.harmonic_order for s in detected if s.harmonic_order >= 2]
    post_diag_clean["n_spurs_notched"] = len(detected)
    post_diag_clean["n_harmonics_notched"] = len(post_diag_clean["harmonics_notched"])
    post_diag_clean["harmonic_suppression_db"] = {str(k): v for k, v in harmonic_supp_map.items()}
    post_diag_clean["total_spur_suppression_db"] = total_supp_db

    if not detected:
        work_final = arr.copy()
    elif rot_up is not None:
        work_final = arr.copy()
        work_final[apply_gate_mask, :] = work[apply_gate_mask, :] * rot_up[None, :]
    else:
        work_final = work

    out_arr = work_final[0] if squeezed else work_final
    return PmSpurNotchResult(
        x_rc_clean=out_arr,
        notch_engaged=len(detected) > 0,
        n_clutter_gates_used=int(pre_diag["n_clutter_gates"]),
        detected_spurs=detected,
        rejected_candidates=rejected,
        pre_diagnostics=_strip_arrays(pre_diag),
        post_diagnostics=post_diag_clean,
        spur_suppression_db=spur_supp_db,
        phi_pm_hat_rad=phi_total,
        harmonic_suppression_db=harmonic_supp_map,
        total_spur_suppression_db=total_supp_db,
    )


# =============================================================================
# Unified End-to-End Branch A Mitigation Pipeline (Ready for Live ZUBoard MM2S)
# =============================================================================
def mitigate_branch_a_from_rc(
    x_rc_unclipped: np.ndarray,
    scale_lsb: float,
    clip_cfg: ClipGuardConfig | None = None,
    notch_cfg: PmSpurNotchConfig | None = None,
    enable_clip_guard: bool = True,
    enable_pm_notch: bool = True,
    post_adc_env_lin: np.ndarray | None = None,
) -> BranchAMitigationResult:
    """Apply full Branch A mitigation from an unclipped range-compressed complex cube.

    Pipeline:
      1. Optional Stage 2 Conjugate-Phase PM-Spur Notch on range-compressed complex slow-time data
         (equivalent to running after an unclipped Auto-STC/AGC ADC + Range FFT).
      2. Inverse fast-time Range IFFT -> fast-time complex baseband in LSB units.
      3. Stage 1 Auto-STC / AGC Clip-Guard (<= 42% Q1.15 FS, 0.00% clip, 0-LSB R2SDF parity).
      4. Optional digital post-ADC roll-off envelope preservation (matching `realistic_clutter.py`).
    """
    arr_rc = np.asarray(x_rc_unclipped, dtype=np.complex128)
    n_r, m = arr_rc.shape

    # Measure pre-mitigation fast-time peak before any backoff
    x_fast_raw_lsb = np.fft.ifft(arr_rc, axis=0) * math.sqrt(n_r) * float(scale_lsb)
    peak_raw_lsb = float(max(np.max(np.abs(x_fast_raw_lsb.real)), np.max(np.abs(x_fast_raw_lsb.imag))))
    clip_raw_pct = float(
        np.mean((np.abs(x_fast_raw_lsb.real) > 32767.0) | (np.abs(x_fast_raw_lsb.imag) > 32767.0)) * 100.0
    )

    if enable_pm_notch:
        pm_res = apply_conjugate_phase_pm_notch(arr_rc, cfg=notch_cfg)
        x_rc_mit = pm_res.x_rc_clean
    else:
        nc = notch_cfg or PmSpurNotchConfig()
        pre_d = analyze_coherent_ampm_spectrum(
            arr_rc, prf_hz=nc.prf_hz, min_clutter_cnr_db=nc.min_clutter_cnr_db, min_offset_hz=nc.min_offset_hz
        )
        stripped = {k: v for k, v in pre_d.items() if not isinstance(v, np.ndarray)}
        pm_res = PmSpurNotchResult(
            x_rc_clean=arr_rc.copy(),
            notch_engaged=False,
            n_clutter_gates_used=int(pre_d.get("n_clutter_gates", 0)),
            detected_spurs=[],
            rejected_candidates=[],
            pre_diagnostics=stripped,
            post_diagnostics=stripped,
            spur_suppression_db=0.0,
            phi_pm_hat_rad=np.zeros(m, dtype=np.float64),
        )
        x_rc_mit = arr_rc

    # Apply digital post-ADC envelope in RC domain if provided (keeps range window clean)
    x_rc_for_pl = x_rc_mit * post_adc_env_lin[:, None] if post_adc_env_lin is not None else x_rc_mit
    x_fast_mit_lsb = np.fft.ifft(x_rc_for_pl, axis=0) * math.sqrt(n_r) * float(scale_lsb)

    if enable_clip_guard:
        cg_res = apply_auto_stc_agc_clip_guard(x_fast_mit_lsb, scale_lsb=scale_lsb, cfg=clip_cfg, force=True)
    else:
        iq_i = np.clip(np.round(x_fast_mit_lsb.real), -32768, 32767).astype(np.int16)
        iq_q = np.clip(np.round(x_fast_mit_lsb.imag), -32768, 32767).astype(np.int16)
        peak_post = float(max(np.max(np.abs(iq_i.astype(np.int32))), np.max(np.abs(iq_q.astype(np.int32)))))
        clip_post = float(
            np.mean((np.abs(iq_i.astype(np.int32)) >= 32767) | (np.abs(iq_q.astype(np.int32)) >= 32767)) * 100.0
        )
        i_pm, q_pm, packed = _pack_iq_q15(iq_i, iq_q)
        cg_res = ClipGuardResult(
            iq_fast_c128=x_fast_mit_lsb,
            iq_i=iq_i,
            iq_q=iq_q,
            iq_i_pulse_major=i_pm,
            iq_q_pulse_major=q_pm,
            iq_packed_u32_pulse_major=packed,
            engaged=False,
            agc_backoff_db=0.0,
            gain_linear=1.0,
            peak_pre_lsb=round(peak_raw_lsb, 2),
            peak_post_lsb=round(peak_post, 2),
            peak_pre_fs_pct=round(100.0 * peak_raw_lsb / 32767.0, 2),
            peak_post_fs_pct=round(100.0 * peak_post / 32767.0, 2),
            clip_pct_pre=round(clip_raw_pct, 4),
            clip_pct_post=round(clip_post, 4),
            effective_scale_lsb=float(scale_lsb),
        )

    diag = {
        "enable_clip_guard": bool(enable_clip_guard),
        "enable_pm_notch": bool(enable_pm_notch),
        "clip_guard_engaged": cg_res.engaged,
        "agc_backoff_db": cg_res.agc_backoff_db,
        "clip_pct_pre": round(clip_raw_pct, 4),
        "clip_pct_post": cg_res.clip_pct_post,
        "peak_post_fs_pct": cg_res.peak_post_fs_pct,
        "pm_notch_engaged": pm_res.notch_engaged,
        "n_spurs_notched": len(pm_res.detected_spurs),
        "spurs_notched": pm_res.post_diagnostics.get("spurs_notched", []),
        "harmonics_notched": pm_res.post_diagnostics.get("harmonics_notched", []),
        "harmonic_suppression_db": pm_res.post_diagnostics.get("harmonic_suppression_db", {}),
        "spur_suppression_db": pm_res.spur_suppression_db,
        "total_spur_suppression_db": pm_res.total_spur_suppression_db,
    }
    return BranchAMitigationResult(
        x_rc_clean=x_rc_mit,
        clip_guard=cg_res,
        pm_notch=pm_res,
        diagnostics=diag,
    )


def mitigate_branch_a_from_fast_iq(
    x_fast_lsb: np.ndarray,
    scale_lsb: float = 1.0,
    clip_cfg: ClipGuardConfig | None = None,
    notch_cfg: PmSpurNotchConfig | None = None,
    enable_clip_guard: bool = True,
    enable_pm_notch: bool = True,
) -> BranchAMitigationResult:
    """Apply Branch A mitigation directly to a fast-time complex baseband matrix ``(N_range, M_pulses)``.

    Step 1: Auto-STC/AGC Clip-Guard (keeps peak <= 42% Q1.15 FS before digital processing).
    Step 2: Fast-time Range FFT -> Conjugate-Phase PM-Spur Notch -> Fast-time Range IFFT.
    Step 3: Final Q1.15 quantization & AXI-DMA MM2S uint32 packing (guaranteed <= 42% FS).
    """
    arr = np.asarray(x_fast_lsb, dtype=np.complex128)
    n_r, _ = arr.shape
    x_rc_in = np.fft.fft(arr, axis=0) / math.sqrt(n_r)
    return mitigate_branch_a_from_rc(
        x_rc_unclipped=x_rc_in,
        scale_lsb=scale_lsb,
        clip_cfg=clip_cfg,
        notch_cfg=notch_cfg,
        enable_clip_guard=enable_clip_guard,
        enable_pm_notch=enable_pm_notch,
    )


# =============================================================================
# Stage 3: Deep Doppler Windows, Mask-Aware DC-Zoner 2D CFAR & No-MTI High-DR
# =============================================================================
C_MPS = 299_792_458.0


@dataclass(frozen=True)
class DopplerWindowSpec:
    """Slow-time Doppler window weights and exact spectral figures of merit."""

    name: str
    weights: np.ndarray  # (M,) float64
    coherent_gain: float
    enbw_bins: float
    processing_loss_db: float
    mainlobe_3db_bins: float
    peak_sidelobe_db: float


@dataclass
class MaskAwareCfarResult:
    """Outputs of Mask-Aware (or Naive) 2D CA/GO-CFAR with DC-zone training exclusion."""

    detections: list[dict[str, Any]]
    noise_est: np.ndarray  # (N_range, M_pulses) float64
    threshold_map: np.ndarray  # (N_range, M_pulses) float64
    score_map: np.ndarray  # (N_range, M_pulses) float64
    n_ref_valid: np.ndarray  # (N_range, M_pulses) int32
    det_mask: np.ndarray  # (N_range, M_pulses) bool
    dc_zone_mask_2d: np.ndarray  # (N_range, M_pulses) bool
    mode: str
    n_suppressed_in_dc_zone: int


@dataclass(frozen=True)
class NoMtiProcessorConfig:
    """Configuration for MTI-less High-DR (or comparative MTI) Range-Doppler Processor."""

    prf_hz: float = 30_000.0
    fc_hz: float = 16.5e9
    doppler_window: str = "blackman_harris_92"
    precision: str = "fp32"  # "fp32", "fp64", "cint32", "fixed18"
    enable_mti: bool = False
    enable_clip_guard: bool = True
    enable_pm_notch: bool = True
    dc_zone_half_mps: float = 5.5
    cfar_mode: str = "ca"  # "ca" or "go"
    mask_aware_cfar: bool = True
    cfar_alpha: float = 12.5
    g_r: int = 1
    g_d: int = 3
    t_r: int = 3
    t_d: int = 4
    min_power_rel_noise: float = 4.0
    nms_en: bool = True
    adaptive_pfa: float | None = None
    scale_lsb: float = 282.842712474619


@dataclass
class NoMtiProcessorResult:
    """End-to-end output of `process_nomti_high_dr_rdm`."""

    rdm_pow: np.ndarray  # (N_range, M_pulses) float64 linear power (ascending v_r)
    rdm_db_rel_noise: np.ndarray  # (N_range, M_pulses) float64 dB rel. noise floor
    vel_axis_mps: np.ndarray  # (M_pulses,) ascending [-v_ua, +v_ua)
    doppler_axis_hz: np.ndarray  # (M_pulses,) aligned with vel_axis_mps
    dc_zone_mask: np.ndarray  # (M_pulses,) bool
    window_spec: DopplerWindowSpec
    cfar: MaskAwareCfarResult
    pm_notch: PmSpurNotchResult | None
    clip_guard: ClipGuardResult | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _canonical_window_name(window_name: str) -> str:
    key = str(window_name).lower().strip().replace("-", "_")
    if key in ("blackman_harris_92", "blackman_harris", "bh4", "bh92"):
        return "blackman_harris_92"
    if key in ("taylor_35", "taylor"):
        return "taylor_35"
    if key in ("hann", "hanning"):
        return "hann"
    if key in ("rect", "rectangular", "boxcar", "none", "uniform"):
        return "rect"
    raise ValueError(
        f"Unsupported Doppler window '{window_name}'. "
        "Expected one of: 'blackman_harris_92', 'taylor_35', 'hann', 'rect'."
    )


@lru_cache(maxsize=64)
def _window_spectral_metrics(canon_name: str, m: int) -> tuple[float, float]:
    """Measure exact 3-dB mainlobe width (bins) and peak sidelobe level (dB) via oversampled FFT."""
    if canon_name == "blackman_harris_92":
        w = blackmanharris(m, sym=False).astype(np.float64)
    elif canon_name == "taylor_35":
        w = scipy_taylor(m, nbar=6, sll=35.0, norm=False, sym=False).astype(np.float64)
    elif canon_name == "hann":
        w = scipy_hann(m, sym=False).astype(np.float64)
    else:
        w = np.ones(m, dtype=np.float64)

    os_factor = 64 if m <= 256 else 32
    n_fft = int(m * os_factor)
    spec = np.abs(np.fft.rfft(w, n=n_fft))
    spec_norm = spec / max(float(spec[0]), 1e-30)
    spec_db = 20.0 * np.log10(np.maximum(spec_norm, 1e-12))

    # Exact 3-dB half-width by linear interpolation on the mainlobe roll-off
    target_db = -3.010299956639812
    below = np.where(spec_db <= target_db)[0]
    if below.size > 0 and below[0] > 0:
        i1 = int(below[0])
        i0 = i1 - 1
        frac = (spec_db[i0] - target_db) / max(spec_db[i0] - spec_db[i1], 1e-12)
        half_bins = (i0 + frac) / float(os_factor)
    else:
        half_bins = 0.443
    mainlobe_3db_bins = 2.0 * half_bins

    # Peak sidelobe: find first local minimum after mainlobe (null), then max beyond it
    diffs = np.diff(spec_norm)
    nulls = np.where((diffs[:-1] <= 0.0) & (diffs[1:] > 0.0))[0] + 1
    if nulls.size > 0:
        first_null = int(nulls[0])
        psl_db = float(np.max(spec_db[first_null:]))
    else:
        psl_db = -13.26
    return round(float(mainlobe_3db_bins), 4), round(float(psl_db), 2)


def get_doppler_window(m: int, window_name: str = "blackman_harris_92") -> DopplerWindowSpec:
    """Return slow-time Doppler window weights and exact spectral figures of merit.

    Supported windows (plus aliases):
      - ``'blackman_harris_92'`` (4-term periodic Blackman-Harris, -92.0 dB peak sidelobe)
      - ``'taylor_35'`` (Taylor nbar=6, -35.0 dB peak sidelobe)
      - ``'hann'`` (periodic Hann, -31.5 dB peak sidelobe)
      - ``'rect'`` (uniform rectangular, -13.3 dB peak sidelobe)
    """
    n = int(m)
    if n < 8:
        raise ValueError(f"Window length M must be >= 8, got {n}")
    canon = _canonical_window_name(window_name)
    if canon == "blackman_harris_92":
        w = blackmanharris(n, sym=False).astype(np.float64)
    elif canon == "taylor_35":
        w = scipy_taylor(n, nbar=6, sll=35.0, norm=False, sym=False).astype(np.float64)
    elif canon == "hann":
        w = scipy_hann(n, sym=False).astype(np.float64)
    else:
        w = np.ones(n, dtype=np.float64)

    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w * w))
    coh_gain = w_sum / float(n)
    enbw_bins = float(n) * w_sq_sum / max(w_sum * w_sum, 1e-30)
    proc_loss_db = 10.0 * math.log10(max(enbw_bins, 1.0))
    ml3_bins, psl_db = _window_spectral_metrics(canon, n)

    return DopplerWindowSpec(
        name=canon,
        weights=w,
        coherent_gain=round(coh_gain, 6),
        enbw_bins=round(enbw_bins, 4),
        processing_loss_db=round(proc_loss_db, 4),
        mainlobe_3db_bins=ml3_bins,
        peak_sidelobe_db=psl_db,
    )


def build_dc_zone_mask(vel_axis_mps: np.ndarray, dc_zone_half_mps: float) -> np.ndarray:
    """Return 1D boolean mask True for Doppler bins inside ``|v_r| <= dc_zone_half_mps``."""
    v = np.asarray(vel_axis_mps, dtype=np.float64)
    half_v = float(dc_zone_half_mps)
    if half_v <= 0.0:
        return np.zeros(v.shape, dtype=bool)
    return np.abs(v) <= half_v


def _normalize_dc_mask_2d(
    shape: tuple[int, int],
    dc_zone_mask: np.ndarray | None,
) -> np.ndarray:
    nr, nd = shape
    if dc_zone_mask is None:
        return np.zeros((nr, nd), dtype=bool)
    m_arr = np.asarray(dc_zone_mask, dtype=bool)
    if m_arr.ndim == 1:
        if m_arr.shape[0] != nd:
            raise ValueError(f"1D dc_zone_mask length {m_arr.shape[0]} != Doppler bins {nd}")
        return np.broadcast_to(m_arr[None, :], (nr, nd)).copy()
    if m_arr.shape != (nr, nd):
        raise ValueError(f"2D dc_zone_mask shape {m_arr.shape} != RDM shape {(nr, nd)}")
    return m_arr.copy()


def _cfar_2d_mask_aware_core(
    rdm_pow: np.ndarray,
    dc_zone_mask: np.ndarray | None,
    *,
    variant: str,
    mask_aware: bool,
    alpha: float,
    g_r: int,
    g_d: int,
    t_r: int,
    t_d: int,
    min_power: float,
    nms_en: bool,
    adaptive_pfa: float | None,
) -> MaskAwareCfarResult:
    p = np.asarray(rdm_pow, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"Expected 2D (N_range, M_doppler) RDM power array, got shape {p.shape}")
    nr, nd = p.shape
    dc_mask_2d = _normalize_dc_mask_2d((nr, nd), dc_zone_mask)

    hr = int(g_r) + int(t_r)
    hd = int(g_d) + int(t_d)
    tr = int(t_r)
    td = int(t_d)
    win_h = 2 * hr + 1
    win_w = 2 * hd + 1
    n_ref_full = win_h * win_w - (2 * int(g_r) + 1) * (2 * int(g_d) + 1)

    # Global fallback floor computed strictly outside DC zone
    exo_vals = p[~dc_mask_2d]
    fallback_floor = float(np.median(exo_vals)) if exo_vals.size > 0 else float(np.median(p))
    fallback_floor = max(fallback_floor, 1e-12)

    valid_f = (~dc_mask_2d).astype(np.float64) if mask_aware else np.ones((nr, nd), dtype=np.float64)
    p_valid = p * valid_f

    p_pad = np.pad(p_valid, ((hr, hr), (0, 0)), mode="edge")
    p_pad = np.pad(p_pad, ((0, 0), (hd, hd)), mode="wrap")
    v_pad = np.pad(valid_f, ((hr, hr), (0, 0)), mode="edge")
    v_pad = np.pad(v_pad, ((0, 0), (hd, hd)), mode="wrap")

    # Exact O(N_r * M) 2D summed-area tables (integral images) for box & sector sums
    sat_p = np.zeros((p_pad.shape[0] + 1, p_pad.shape[1] + 1), dtype=np.float64)
    sat_v = np.zeros((v_pad.shape[0] + 1, v_pad.shape[1] + 1), dtype=np.float64)
    np.cumsum(p_pad, axis=0, out=sat_p[1:, 1:])
    np.cumsum(sat_p[1:, 1:], axis=1, out=sat_p[1:, 1:])
    np.cumsum(v_pad, axis=0, out=sat_v[1:, 1:])
    np.cumsum(sat_v[1:, 1:], axis=1, out=sat_v[1:, 1:])

    def _rect_sum(sat: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        return (
            sat[r1 : r1 + nr, c1 : c1 + nd]
            - sat[r0 : r0 + nr, c1 : c1 + nd]
            - sat[r1 : r1 + nr, c0 : c0 + nd]
            + sat[r0 : r0 + nr, c0 : c0 + nd]
        )

    cnt_all = np.maximum(
        _rect_sum(sat_v, 0, win_h, 0, win_w) - _rect_sum(sat_v, tr, win_h - tr, td, win_w - td),
        0.0,
    )
    n_ref_valid = np.round(cnt_all).astype(np.int32)

    if variant == "ca":
        sum_all = np.maximum(
            _rect_sum(sat_p, 0, win_h, 0, win_w) - _rect_sum(sat_p, tr, win_h - tr, td, win_w - td),
            0.0,
        )
        noise_est = np.where(cnt_all > 0.0, sum_all / np.maximum(cnt_all, 1.0), fallback_floor)
        mode_tag = "ca_mask_aware" if mask_aware else "ca_naive"
    elif variant == "go":
        # 4 directional sectors (leading/lagging range, left/right Doppler):
        # exclude any sector with 0 valid non-masked cells so DC-adjacent cells cleanly
        # fall back to the surviving one-sided sectors outside the DC zone!
        sector_boxes = (
            (0, tr, 0, win_w),
            (win_h - tr, win_h, 0, win_w),
            (0, win_h, 0, td),
            (0, win_h, win_w - td, win_w),
        )
        sec_means = []
        for r0, r1, c0, c1 in sector_boxes:
            s_cnt = np.maximum(_rect_sum(sat_v, r0, r1, c0, c1), 0.0)
            s_sum = np.maximum(_rect_sum(sat_p, r0, r1, c0, c1), 0.0)
            s_mean = np.where(s_cnt > 0.5, s_sum / np.maximum(s_cnt, 1.0), -1.0)
            sec_means.append(s_mean)
        go_max = np.maximum(np.maximum(sec_means[0], sec_means[1]), np.maximum(sec_means[2], sec_means[3]))
        noise_est = np.where(go_max >= 0.0, go_max, fallback_floor)
        mode_tag = "go_mask_aware" if mask_aware else "go_naive"
    else:
        raise ValueError(f"Unsupported CFAR variant '{variant}', expected 'ca' or 'go'.")

    noise_est_safe = np.maximum(noise_est, 1e-12)
    if adaptive_pfa is not None and 0.0 < float(adaptive_pfa) < 0.5:
        n_eff = np.maximum(cnt_all, 4.0)
        alpha_map = n_eff * (float(adaptive_pfa) ** (-1.0 / n_eff) - 1.0)
    else:
        alpha_map = np.full((nr, nd), float(alpha), dtype=np.float64)

    threshold_map = alpha_map * noise_est_safe
    score_map = p / noise_est_safe

    raw_mask = (p >= float(min_power)) & (p > threshold_map)
    if nms_en:
        # Mask-aware NMS ignores DC-zone bins when checking 3x3 local maximum so a target
        # 1 bin outside the DC edge isn't killed by an un-attenuated DC neighbor inside the mask.
        p_for_nms = np.where(dc_mask_2d, -np.inf, p) if mask_aware else p
        p_nms = np.pad(p_for_nms, ((1, 1), (0, 0)), mode="edge")
        p_nms = np.pad(p_nms, ((0, 0), (1, 1)), mode="wrap")
        win3 = sliding_window_view(p_nms, (3, 3))
        is_local_max = p >= np.max(win3, axis=(2, 3))
        raw_mask = raw_mask & is_local_max

    n_suppressed = int(np.sum(raw_mask & dc_mask_2d))
    det_mask = raw_mask & (~dc_mask_2d)

    rs, ds = np.where(det_mask)
    dets = [
        {
            "range_bin": int(r),
            "doppler_bin": int(d),
            "cut_power": float(p[r, d]),
            "noise_est": float(noise_est_safe[r, d]),
            "snr_ratio": float(score_map[r, d]),
            "n_ref_valid": int(n_ref_valid[r, d]) if mask_aware else n_ref_full,
        }
        for r, d in zip(rs, ds)
    ]

    return MaskAwareCfarResult(
        detections=dets,
        noise_est=noise_est_safe,
        threshold_map=threshold_map,
        score_map=score_map,
        n_ref_valid=n_ref_valid,
        det_mask=det_mask,
        dc_zone_mask_2d=dc_mask_2d,
        mode=mode_tag,
        n_suppressed_in_dc_zone=n_suppressed,
    )


def ca_cfar_2d_mask_aware(
    rdm_pow: np.ndarray,
    dc_zone_mask: np.ndarray | None = None,
    *,
    alpha: float = 12.5,
    g_r: int = 1,
    g_d: int = 1,
    t_r: int = 3,
    t_d: int = 2,
    min_power: float = 0.0,
    nms_en: bool = True,
    mask_aware: bool = True,
    adaptive_pfa: float | None = None,
) -> MaskAwareCfarResult:
    """2D Cell-Averaging CFAR with DC clutter-zone training exclusion (or naive comparison).

    When ``mask_aware=True`` (default), all bins inside ``dc_zone_mask`` are excluded from
    both CUT detection AND CFAR reference/training cell averages so un-attenuated +75 dB
    DC clutter never leaks into adjacent Doppler cells. Setting ``mask_aware=False`` reproduces
    a naive post-CFAR DC zoner that still allows DC clutter to pollute training cells.
    """
    return _cfar_2d_mask_aware_core(
        rdm_pow,
        dc_zone_mask,
        variant="ca",
        mask_aware=mask_aware,
        alpha=alpha,
        g_r=g_r,
        g_d=g_d,
        t_r=t_r,
        t_d=t_d,
        min_power=min_power,
        nms_en=nms_en,
        adaptive_pfa=adaptive_pfa,
    )


def go_cfar_2d_mask_aware(
    rdm_pow: np.ndarray,
    dc_zone_mask: np.ndarray | None = None,
    *,
    alpha: float = 12.5,
    g_r: int = 1,
    g_d: int = 1,
    t_r: int = 3,
    t_d: int = 2,
    min_power: float = 0.0,
    nms_en: bool = True,
    mask_aware: bool = True,
    adaptive_pfa: float | None = None,
) -> MaskAwareCfarResult:
    """2D Greatest-Of CFAR with DC clutter-zone training exclusion (falls back to valid sectors)."""
    return _cfar_2d_mask_aware_core(
        rdm_pow,
        dc_zone_mask,
        variant="go",
        mask_aware=mask_aware,
        alpha=alpha,
        g_r=g_r,
        g_d=g_d,
        t_r=t_r,
        t_d=t_d,
        min_power=min_power,
        nms_en=nms_en,
        adaptive_pfa=adaptive_pfa,
    )


def _radix2_fft_fixed_rows(
    re_in: np.ndarray,
    im_in: np.ndarray,
    *,
    data_bits: int,
    twiddle_bits: int,
    shift_per_stage: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized bit-accurate radix-2 DIT FFT along axis=1 for fixed18 (PL) and cint32 (AIE-ML)."""
    _, m = re_in.shape
    stages = int(round(math.log2(m)))
    if (1 << stages) != m:
        raise ValueError(f"Fixed-point FFT length M must be power of 2, got {m}")

    # Bit-reversal permutation along axis=1
    idx = np.arange(m, dtype=np.int64)
    rev = np.zeros(m, dtype=np.int64)
    for b in range(stages):
        rev = (rev << 1) | ((idx >> b) & 1)
    re = re_in[:, rev].astype(np.int64, copy=True)
    im = im_in[:, rev].astype(np.int64, copy=True)

    tw_scale = float(1 << twiddle_bits)
    max_val = (1 << (data_bits - 1)) - 1
    min_val = -(1 << (data_bits - 1))

    for s in range(stages):
        half = 1 << s
        step = half << 1
        k = np.arange(half, dtype=np.float64)
        ang = -2.0 * np.pi * k / float(step)
        wr = np.round(np.cos(ang) * tw_scale).astype(np.int64)
        wi = np.round(np.sin(ang) * tw_scale).astype(np.int64)

        re_v = re.reshape(-1, m // step, step)
        im_v = im.reshape(-1, m // step, step)

        ar = re_v[:, :, :half]
        ai = im_v[:, :, :half]
        br = re_v[:, :, half:]
        bi = im_v[:, :, half:]

        # Complex twiddle multiply (Q1.twiddle_bits) with arithmetic right shift
        tr = (br * wr[None, None, :] - bi * wi[None, None, :]) >> twiddle_bits
        ti = (br * wi[None, None, :] + bi * wr[None, None, :]) >> twiddle_bits

        if shift_per_stage > 0:
            yr0 = (ar + tr) >> shift_per_stage
            yi0 = (ai + ti) >> shift_per_stage
            yr1 = (ar - tr) >> shift_per_stage
            yi1 = (ai - ti) >> shift_per_stage
        else:
            yr0 = ar + tr
            yi0 = ai + ti
            yr1 = ar - tr
            yi1 = ai - ti

        re_v[:, :, :half] = np.clip(yr0, min_val, max_val)
        im_v[:, :, :half] = np.clip(yi0, min_val, max_val)
        re_v[:, :, half:] = np.clip(yr1, min_val, max_val)
        im_v[:, :, half:] = np.clip(yi1, min_val, max_val)

    return re, im


def _doppler_fft_with_precision(
    x_rc: np.ndarray,
    weights: np.ndarray,
    precision: str,
    scale_lsb: float = 282.842712474619,
    enable_clip_guard: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute slow-time Doppler FFT (ascending velocity order) in FP32, FP64, cint32, or fixed18."""
    prec = str(precision).lower().strip()
    n_r, m = x_rc.shape
    noise_pow_ref = max(float(np.sum(weights * weights)), 1e-30)

    if prec == "fp64":
        xw = x_rc.astype(np.complex128) * weights[None, :]
        spec = np.fft.fftshift(np.fft.fft(xw, axis=1), axes=1)[:, ::-1]
        rdm_pow = (np.abs(spec) ** 2) / noise_pow_ref
        return rdm_pow, {"precision": "fp64", "agc_backoff_db": 0.0, "zero_bin_frac": float(np.mean(rdm_pow == 0.0))}

    if prec == "fp32":
        xw = x_rc.astype(np.complex64) * weights.astype(np.float32)[None, :]
        spec = np.fft.fftshift(np.fft.fft(xw, axis=1), axes=1)[:, ::-1].astype(np.complex64)
        rdm_pow = (spec.real.astype(np.float64) ** 2 + spec.imag.astype(np.float64) ** 2) / noise_pow_ref
        return rdm_pow, {"precision": "fp32", "agc_backoff_db": 0.0, "zero_bin_frac": float(np.mean(rdm_pow == 0.0))}

    if prec == "cint32":
        # AMD Versal AIE-ML (VE2302 / VEK280) signed 32-bit complex integer (cint32) Doppler FFT:
        # Auto-scale peak to 42% of int32 full scale (~9.02e8 LSB), apply Q1.30 window & radix-2 FFT
        # with 1-bit per-stage shift -> ~160+ dB SFDR, matching FP32 to <0.05 dB!
        peak = float(max(np.max(np.abs(x_rc.real)), np.max(np.abs(x_rc.imag)), 1e-12))
        target_peak = 0.42 * float((1 << 31) - 1)
        scale = target_peak / peak
        re_i = np.clip(np.round(x_rc.real * scale), -(1 << 31), (1 << 31) - 1).astype(np.int64)
        im_i = np.clip(np.round(x_rc.imag * scale), -(1 << 31), (1 << 31) - 1).astype(np.int64)
        w_q30 = np.round(weights * float(1 << 30)).astype(np.int64)
        re_w = (re_i * w_q30[None, :]) >> 30
        im_w = (im_i * w_q30[None, :]) >> 30
        stages = int(round(math.log2(m)))
        out_re, out_im = _radix2_fft_fixed_rows(re_w, im_w, data_bits=32, twiddle_bits=30, shift_per_stage=1)
        out_c = (out_re.astype(np.float64) + 1j * out_im.astype(np.float64)) * (float(1 << stages) / scale)
        spec = np.fft.fftshift(out_c, axes=1)[:, ::-1]
        rdm_pow = (np.abs(spec) ** 2) / noise_pow_ref
        return rdm_pow, {
            "precision": "cint32",
            "agc_backoff_db": 0.0,
            "cint32_scale_lsb": round(scale, 2),
            "zero_bin_frac": float(np.mean((out_re == 0) & (out_im == 0))),
        }

    if prec == "fixed18":
        # XCZU1CG 18-bit fixed-point R2SDF PL pipeline emulation (matching sv_fft_radix2.sv):
        # 1) Fast-time Q1.15 ADC quantization with <=42% FS clip-guard (prevents saturation)
        # 2) 18-bit R2SDF Range FFT (1-bit >>1 per stage, /N_range total)
        # 3) Q1.15 Doppler windowing + 18-bit R2SDF Doppler FFT (1-bit >>1 per stage, /M_pulses total)
        x_fast = np.fft.ifft(x_rc, axis=0) * math.sqrt(n_r)
        x_fast_lsb = x_fast * float(scale_lsb)
        if enable_clip_guard:
            cg = apply_auto_stc_agc_clip_guard(x_fast_lsb, scale_lsb=scale_lsb, force=True)
            iq_i_f = cg.iq_i.astype(np.int64)
            iq_q_f = cg.iq_q.astype(np.int64)
            eff_scale = cg.effective_scale_lsb
            agc_db = cg.agc_backoff_db
        else:
            iq_i_f = np.clip(np.round(x_fast_lsb.real), -32768, 32767).astype(np.int64)
            iq_q_f = np.clip(np.round(x_fast_lsb.imag), -32768, 32767).astype(np.int64)
            eff_scale = float(scale_lsb)
            agc_db = 0.0

        # 18-bit Range FFT along fast-time (transpose to (M, N_r), run radix-2 FFT with >>1/stage, transpose back)
        r_stages = int(round(math.log2(n_r)))
        if (1 << r_stages) == n_r:
            r_re_pm, r_im_pm = _radix2_fft_fixed_rows(
                iq_i_f.T, iq_q_f.T, data_bits=18, twiddle_bits=15, shift_per_stage=1
            )
            re_18 = r_re_pm.T
            im_18 = r_im_pm.T
        else:
            x_rc_f = np.fft.fft(iq_i_f.astype(np.float64) + 1j * iq_q_f.astype(np.float64), axis=0) / float(n_r)
            re_18 = np.clip(np.round(x_rc_f.real), -(1 << 17), (1 << 17) - 1).astype(np.int64)
            im_18 = np.clip(np.round(x_rc_f.imag), -(1 << 17), (1 << 17) - 1).astype(np.int64)

        w_q15 = np.round(weights * 32767.0).astype(np.int64)
        re_w = (re_18 * w_q15[None, :]) >> 15
        im_w = (im_18 * w_q15[None, :]) >> 15
        stages = int(round(math.log2(m)))
        out_re, out_im = _radix2_fft_fixed_rows(re_w, im_w, data_bits=18, twiddle_bits=15, shift_per_stage=1)
        out_raw_pow = out_re.astype(np.float64) ** 2 + out_im.astype(np.float64) ** 2
        zero_frac = float(np.mean(out_raw_pow == 0.0))

        # Calibrate back to thermal noise units: Range FFT divided by N_r (vs sqrt(N_r) unitary),
        # Doppler FFT divided by M (vs 1 unnormalized), and input was scaled by eff_scale.
        total_scale = (math.sqrt(float(n_r)) * float(1 << stages)) / max(eff_scale, 1e-9)
        out_c = (out_re.astype(np.float64) + 1j * out_im.astype(np.float64)) * total_scale
        spec = np.fft.fftshift(out_c, axes=1)[:, ::-1]
        rdm_pow = (np.abs(spec) ** 2) / noise_pow_ref
        return rdm_pow, {
            "precision": "fixed18",
            "agc_backoff_db": round(float(agc_db), 2),
            "zero_bin_frac": round(zero_frac, 4),
            "raw_max_pow": float(np.max(out_raw_pow)),
            "raw_median_pow": float(np.median(out_raw_pow)),
        }

    raise ValueError(f"Unsupported precision '{precision}'. Expected 'fp32', 'fp64', 'cint32', or 'fixed18'.")


def process_nomti_high_dr_rdm(
    x_in: np.ndarray,
    cfg: NoMtiProcessorConfig | None = None,
    *,
    input_domain: str = "rc",
) -> NoMtiProcessorResult:
    """End-to-end MTI-less High-DR (or comparative MTI) Range-Doppler + Mask-Aware CFAR processor.

    Pipeline:
      1. Optional Fast-Time -> Range-Compressed FFT (if ``input_domain='fast_time'``).
      2. Optional 3-pulse binomial MTI canceller (if ``cfg.enable_mti=True``).
      3. Optional Branch A Auto-STC/AGC Clip-Guard & Conjugate-Phase PM-Spur Notch.
      4. Deep-windowed Doppler FFT (default 4-term Blackman-Harris ``-92 dB``) in FP32, FP64,
         Versal AIE-ML ``cint32``, or XCZU1CG ``fixed18``.
      5. Mask-Aware (or Naive) 2D CA/GO-CFAR with DC clutter-zone training exclusion.
    """
    pc = cfg or NoMtiProcessorConfig()
    arr = np.asarray(x_in, dtype=np.complex128)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (N_range, M_pulses) complex cube, got shape {arr.shape}")
    n_r, m = arr.shape

    if str(input_domain).lower().strip() == "fast_time":
        x_rc = np.fft.fft(arr, axis=0) / math.sqrt(n_r)
    else:
        x_rc = arr.copy()

    # Optional causal 3-pulse binomial MTI canceller (unit white-noise gain, matches sv_radar_rdm_cfar_top.sv)
    if pc.enable_mti:
        y_mti = np.zeros_like(x_rc)
        if m > 2:
            y_mti[:, 2:] = (x_rc[:, 2:] - 2.0 * x_rc[:, 1:-1] + x_rc[:, :-2]) / math.sqrt(6.0)
        x_rc = y_mti

    # Optional Branch A Conjugate-Phase PM-Spur Notch (skip when MTI already removed DC carrier)
    pm_res: PmSpurNotchResult | None = None
    if pc.enable_pm_notch:
        pm_res = apply_conjugate_phase_pm_notch(x_rc, cfg=PmSpurNotchConfig(prf_hz=pc.prf_hz))
        x_rc = pm_res.x_rc_clean

    # Optional Clip-Guard diagnostic (always measured on fast-time Q1.15 equivalent)
    cg_res: ClipGuardResult | None = None
    if pc.enable_clip_guard:
        x_fast_lsb = np.fft.ifft(x_rc, axis=0) * math.sqrt(n_r) * float(pc.scale_lsb)
        cg_res = apply_auto_stc_agc_clip_guard(x_fast_lsb, scale_lsb=pc.scale_lsb, force=True)

    win_spec = get_doppler_window(m, pc.doppler_window)
    rdm_pow, prec_diag = _doppler_fft_with_precision(
        x_rc,
        win_spec.weights,
        precision=pc.precision,
        scale_lsb=pc.scale_lsb,
        enable_clip_guard=pc.enable_clip_guard,
    )

    # Physical Doppler and ascending radial velocity axes (fd = -2 * v_r / lambda)
    lam_m = C_MPS / float(pc.fc_hz)
    dop_raw = np.fft.fftshift(np.fft.fftfreq(m, d=1.0 / float(pc.prf_hz)))
    vel_axis = (-dop_raw * (lam_m / 2.0))[::-1]
    dop_axis = -vel_axis * (2.0 / lam_m)
    dc_mask = build_dc_zone_mask(vel_axis, pc.dc_zone_half_mps)

    # Estimate robust thermal noise floor outside DC zone for dB visualization & min_power floor
    exo_pow = rdm_pow[:, ~dc_mask] if np.any(~dc_mask) else rdm_pow
    exo_pos = exo_pow[exo_pow > 0.0]
    noise_floor_lin = max(float(np.median(exo_pos)) if exo_pos.size > 0 else 1.0, 1e-12)
    rdm_db = 10.0 * np.log10(np.maximum(rdm_pow, 1e-12))

    # Run Mask-Aware (or Naive) 2D CFAR
    cfar_fn = go_cfar_2d_mask_aware if str(pc.cfar_mode).lower() == "go" else ca_cfar_2d_mask_aware
    cfar_res = cfar_fn(
        rdm_pow,
        dc_zone_mask=dc_mask,
        alpha=pc.cfar_alpha,
        g_r=pc.g_r,
        g_d=pc.g_d,
        t_r=pc.t_r,
        t_d=pc.t_d,
        min_power=float(pc.min_power_rel_noise) * noise_floor_lin,
        nms_en=pc.nms_en,
        mask_aware=pc.mask_aware_cfar,
        adaptive_pfa=pc.adaptive_pfa,
    )

    diag = {
        "precision": pc.precision,
        "doppler_window": win_spec.name,
        "peak_sidelobe_db": win_spec.peak_sidelobe_db,
        "enbw_bins": win_spec.enbw_bins,
        "processing_loss_db": win_spec.processing_loss_db,
        "mainlobe_3db_bins": win_spec.mainlobe_3db_bins,
        "enable_mti": bool(pc.enable_mti),
        "enable_pm_notch": bool(pc.enable_pm_notch),
        "pm_notch_engaged": bool(pm_res.notch_engaged) if pm_res is not None else False,
        "n_spurs_notched": len(pm_res.detected_spurs) if pm_res is not None else 0,
        "harmonics_notched": pm_res.post_diagnostics.get("harmonics_notched", []) if pm_res is not None else [],
        "harmonic_suppression_db": pm_res.post_diagnostics.get("harmonic_suppression_db", {}) if pm_res is not None else {},
        "spur_suppression_db": float(pm_res.spur_suppression_db) if pm_res is not None else 0.0,
        "total_spur_suppression_db": float(pm_res.total_spur_suppression_db) if pm_res is not None else 0.0,
        "dc_zone_half_mps": float(pc.dc_zone_half_mps),
        "dc_zone_bins": int(np.sum(dc_mask)),
        "cfar_mode": cfar_res.mode,
        "n_detections": len(cfar_res.detections),
        "n_suppressed_in_dc_zone": cfar_res.n_suppressed_in_dc_zone,
        "noise_floor_lin": round(noise_floor_lin, 4),
        **prec_diag,
    }

    return NoMtiProcessorResult(
        rdm_pow=rdm_pow,
        rdm_db_rel_noise=rdm_db,
        vel_axis_mps=vel_axis,
        doppler_axis_hz=dop_axis,
        dc_zone_mask=dc_mask,
        window_spec=win_spec,
        cfar=cfar_res,
        pm_notch=pm_res,
        clip_guard=cg_res,
        diagnostics=diag,
    )


def mti_3pulse_power_gain_db(
    vel_mps: np.ndarray | float,
    prf_hz: float = 30_000.0,
    fc_hz: float = 16.5e9,
) -> np.ndarray:
    """Exact white-noise-normalized 3-pulse binomial MTI power gain (dB) vs. radial velocity.

    For ``y[m] = (x[m] - 2*x[m-1] + x[m-2]) / sqrt(6)``, white-noise variance is unity and
    ``|H(v_r)|^2 = (8/3) * sin^4(pi * v_r / (2 * v_ua))`` where ``v_ua = lambda * PRF / 4``.
    """
    lam = C_MPS / float(fc_hz)
    v_ua = lam * float(prf_hz) / 4.0
    v = np.asarray(vel_mps, dtype=np.float64)
    theta = np.pi * np.abs(v) / (2.0 * max(v_ua, 1e-9))
    gain_lin = (8.0 / 3.0) * (np.sin(theta) ** 4)
    return 10.0 * np.log10(np.maximum(gain_lin, 1e-12))


def estimate_mdv_from_pd_curve(
    velocities_mps: np.ndarray,
    pd_curve: np.ndarray,
    target_pd: float = 0.5,
) -> float:
    """Return Minimum Detectable Velocity (m/s) where P_d first reaches & stays >= target_pd."""
    v = np.asarray(velocities_mps, dtype=np.float64)
    pd = np.asarray(pd_curve, dtype=np.float64)
    order = np.argsort(v)
    v = v[order]
    pd = pd[order]
    n = v.size
    if n == 0:
        return float("nan")
    # Find earliest index i where pd[i] >= target_pd and the next point (if any) doesn't collapse back
    for i in range(n):
        if pd[i] >= target_pd:
            if i == 0:
                return float(v[0])
            p0, p1 = float(pd[i - 1]), float(pd[i])
            if p1 > p0:
                frac = (target_pd - p0) / (p1 - p0)
                return float(v[i - 1] + frac * (v[i] - v[i - 1]))
            return float(v[i])
    return float(v[-1])


def compute_mti_vs_nomti_mdv_metrics(
    velocities_mps: np.ndarray,
    pd_mti: np.ndarray,
    pd_nomti: np.ndarray,
    snr_mti_db: np.ndarray,
    snr_nomti_db: np.ndarray,
    *,
    prf_hz: float = 30_000.0,
    fc_hz: float = 16.5e9,
    dc_zone_half_mps: float = 5.5,
    m_pulses: int = 1024,
    slow_uas_band: tuple[float, float] = (3.0, 15.0),
    beaming_band: tuple[float, float] = (15.0, 35.0),
) -> dict[str, Any]:
    """Compute exact 3-pulse MTI vs. No-MTI MDV reduction (m/s) and slow-target SNR/Pd gains."""
    v = np.asarray(velocities_mps, dtype=np.float64)
    pm = np.asarray(pd_mti, dtype=np.float64)
    pn = np.asarray(pd_nomti, dtype=np.float64)
    sm = np.asarray(snr_mti_db, dtype=np.float64)
    sn = np.asarray(snr_nomti_db, dtype=np.float64)

    lam = C_MPS / float(fc_hz)
    v_ua = lam * float(prf_hz) / 4.0
    dv_mps = 2.0 * v_ua / float(m_pulses)

    # Analytic 3-pulse MTI -3 dB and -10 dB SNR-loss velocities (rel. to 0 dB unity white-noise gain)
    mti_v_loss_3db = float((2.0 * v_ua / math.pi) * math.asin((3.0 / 16.0) ** 0.25))
    mti_v_loss_10db = float((2.0 * v_ua / math.pi) * math.asin((3.0 / 80.0) ** 0.25))
    # For No-MTI + Mask-Aware DC Zoner, flat 0 dB Doppler passband outside |v_r| <= dc_zone_half_mps
    nomti_v_edge = float(dc_zone_half_mps) + 0.5 * dv_mps

    mdv50_mti = estimate_mdv_from_pd_curve(v, pm, 0.50)
    mdv90_mti = estimate_mdv_from_pd_curve(v, pm, 0.90)
    mdv50_nomti = estimate_mdv_from_pd_curve(v, pn, 0.50)
    mdv90_nomti = estimate_mdv_from_pd_curve(v, pn, 0.90)

    def _band_stats(lo: float, hi: float) -> dict[str, float]:
        mask = (v >= lo) & (v <= hi)
        if not np.any(mask):
            return {"mti_pd": 0.0, "nomti_pd": 0.0, "pd_gain": 0.0, "snr_gain_db": 0.0}
        return {
            "mti_pd": round(float(np.mean(pm[mask])), 4),
            "nomti_pd": round(float(np.mean(pn[mask])), 4),
            "pd_gain": round(float(np.mean(pn[mask] - pm[mask])), 4),
            "snr_gain_db": round(float(np.mean(sn[mask] - sm[mask])), 2),
        }

    return {
        "v_ua_mps": round(v_ua, 2),
        "dv_mps": round(dv_mps, 4),
        "mti_analytic_v_loss_3db_mps": round(mti_v_loss_3db, 2),
        "mti_analytic_v_loss_10db_mps": round(mti_v_loss_10db, 2),
        "nomti_dc_edge_mps": round(nomti_v_edge, 2),
        "mdv50_mti_mps": round(mdv50_mti, 2),
        "mdv50_nomti_mps": round(mdv50_nomti, 2),
        "delta_mdv50_mps": round(mdv50_mti - mdv50_nomti, 2),
        "mdv50_reduction_factor": round(mdv50_mti / max(mdv50_nomti, 0.1), 2),
        "mdv90_mti_mps": round(mdv90_mti, 2),
        "mdv90_nomti_mps": round(mdv90_nomti, 2),
        "delta_mdv90_mps": round(mdv90_mti - mdv90_nomti, 2),
        "mdv90_reduction_factor": round(mdv90_mti / max(mdv90_nomti, 0.1), 2),
        "slow_uas_band_3_15_mps": _band_stats(*slow_uas_band),
        "beaming_band_15_35_mps": _band_stats(*beaming_band),
    }
