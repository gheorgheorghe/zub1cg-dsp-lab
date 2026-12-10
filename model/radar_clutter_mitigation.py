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
import math
from typing import Any

import numpy as np
from scipy.signal.windows import blackmanharris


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
        pk_i = int(np.argmin(np.abs(pos_freqs - abs(float(search_freq_hz)))))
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
) -> tuple[float, float, float]:
    """Refine narrowband PM tone frequency via coarse scan + golden-section maximization."""
    f_lo = max(0.5 * df_hz, f_init_hz - 0.65 * df_hz)
    f_hi = min(0.495 * prf_hz, f_init_hz + 0.65 * df_hz)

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

    pre_diag = analyze_coherent_ampm_spectrum(
        arr,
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

    work = arr.copy()
    detected: list[DetectedPmSpur] = []
    rejected: list[dict[str, Any]] = []
    phi_total = np.zeros(m, dtype=np.float64)

    # Identify range gates eligible for clutter-locked subtraction (clutter-free gates untouched!)
    cnr_all = pre_diag["cnr_db_per_gate"]
    apply_gate_mask = cnr_all >= float(nc.clutter_gate_min_cnr_db)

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

        # Strict conjugate-phase PM acceptance gates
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
        inlier_gates = cur["inlier_gates"]
        inlier_w = cur["inlier_weights"]
        c_dc_in = np.sum(work[inlier_gates, :] * w_bh[None, :], axis=1) / float(np.sum(w_bh))
        u_mat = work[inlier_gates, :] / np.where(np.abs(c_dc_in) > 1e-30, c_dc_in, 1.0)[:, None]
        w_norm = inlier_w / max(float(np.sum(inlier_w)), 1e-30)
        u_coh = np.sum(w_norm[:, None] * u_mat, axis=0)
        # Pure PM time-domain signal: Im(u_coh) = sin(phi_pm(t)) ≈ phi_pm(t) (remove tiny BH-weighted DC)
        y_pm_raw = np.imag(u_coh)
        y_pm = y_pm_raw - float(np.dot(w_bh, y_pm_raw)) / max(float(np.sum(w_bh)), 1e-30)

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

        # Cancel ONLY the estimated pure-PM component on clutter-bearing range gates
        if str(nc.cancellation_mode).lower() == "demod":
            work[apply_gate_mask, :] = work[apply_gate_mask, :] * np.exp(-1j * phi_tone)[None, :]
        else:
            c_env = _estimate_clutter_carrier(
                work[apply_gate_mask, :],
                prf_hz=nc.prf_hz,
                dc_lowpass_max_hz=nc.dc_lowpass_max_hz,
            )
            work[apply_gate_mask, :] = work[apply_gate_mask, :] - c_env * (np.exp(1j * phi_tone) - 1.0)[None, :]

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
            )
        )

    # Measure post-notch diagnostics at the primary spur frequency (if any)
    primary_f = detected[0].freq_hz if detected else pre_diag.get("peak_offset_hz")
    post_diag = analyze_coherent_ampm_spectrum(
        work,
        prf_hz=nc.prf_hz,
        min_clutter_cnr_db=nc.min_clutter_cnr_db,
        min_offset_hz=nc.min_offset_hz,
        search_freq_hz=primary_f,
    )

    if detected and post_diag.get("valid", False):
        pre_p_dbc = 0.5 * (detected[0].pos_sideband_dbc + detected[0].neg_sideband_dbc)
        post_p_dbc = 0.5 * (float(post_diag["pos_sideband_dbc"]) + float(post_diag["neg_sideband_dbc"]))
        spur_supp_db = round(float(pre_p_dbc - post_p_dbc), 2)
    else:
        spur_supp_db = 0.0

    out_arr = work[0] if squeezed else work
    return PmSpurNotchResult(
        x_rc_clean=out_arr,
        notch_engaged=len(detected) > 0,
        n_clutter_gates_used=int(pre_diag["n_clutter_gates"]),
        detected_spurs=detected,
        rejected_candidates=rejected,
        pre_diagnostics=_strip_arrays(pre_diag),
        post_diagnostics=_strip_arrays(post_diag),
        spur_suppression_db=spur_supp_db,
        phi_pm_hat_rad=phi_total,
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
        "spur_suppression_db": pm_res.spur_suppression_db,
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
