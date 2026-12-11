"""Unit and falsification tests for Branch A Clutter Mitigation (`model/radar_clutter_mitigation.py`).

Verifies:
  1. Auto-STC / AGC Clip-Guard enforces <= 42% Q1.15 FS, 0.00% clip, exact calibrated backoff dB,
     and no-op passthrough on clean low-level inputs.
  2. Conjugate-phase PM-spur estimator & notch suppresses on-bin and off-bin (2800 Hz on 468.75 Hz
     grid) PM spurs + 2nd harmonic by > 30 dB.
  3. Strict falsification negative controls: Pure AM ripple, broadband wind-turbine blade flash,
     one-sided moving targets, and noise-only CPIs MUST NOT trigger the PM notch (0.0 dB change).
  4. Moving-target safety: off-spur target AND co-frequency (+2.81 kHz) target (both separate range
     gate and co-located in the exact same clutter range gate!) suffer < 0.5 dB SNR loss.
  5. End-to-end Torrance real-DEM integration (`simulate_tower_clutter_cpi` with
     `enable_stc_agc=True, enable_pm_spur_notch=True`) preserves backwards compatibility when
     disabled and eliminates live-grid PL CA-CFAR spur false alarms when enabled.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.radar_clutter_mitigation import (  # noqa: E402
    ClipGuardConfig,
    NoMtiProcessorConfig,
    PmSpurNotchConfig,
    apply_auto_stc_agc_clip_guard,
    apply_conjugate_phase_pm_notch,
    build_dc_zone_mask,
    ca_cfar_2d_mask_aware,
    compute_mti_vs_nomti_mdv_metrics,
    get_doppler_window,
    go_cfar_2d_mask_aware,
    mitigate_branch_a_from_fast_iq,
    mitigate_branch_a_from_rc,
    process_nomti_high_dr_rdm,
)
from model.radar_dsp_fixed import run_rdm_pipeline_fixed  # noqa: E402
from model.realistic_clutter import (  # noqa: E402
    MonostaticRadarConfig,
    MovingTarget,
    simulate_tower_clutter_cpi,
)


def _synth_clutter_cube(
    n_range: int = 64,
    m_pulses: int = 64,
    prf_hz: float = 30_000.0,
    cnr_db: float = 72.0,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize clean stationary clutter (N_r, M) + unit thermal AWGN + time vector."""
    rng = np.random.default_rng(seed)
    t_m = np.arange(m_pulses, dtype=np.float64) / prf_hz
    amp = (10.0 ** (cnr_db / 20.0)) / np.sqrt(m_pulses)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=(n_range, 1))
    clut = amp * np.exp(1j * ph) * np.ones((1, m_pulses), dtype=np.complex128)
    noise = (rng.standard_normal((n_range, m_pulses)) + 1j * rng.standard_normal((n_range, m_pulses))) / np.sqrt(2.0)
    return clut, noise, t_m


def test_auto_stc_agc_clip_guard_prevents_clipping_and_preserves_calibration() -> None:
    """Heavy over-range baseband is backed off cleanly to <= 42% Q1.15 FS with exact dB receipt."""
    rng = np.random.default_rng(7)
    x_over = (rng.standard_normal((256, 64)) + 1j * rng.standard_normal((256, 64))) * 65_000.0
    res = apply_auto_stc_agc_clip_guard(x_over, scale_lsb=282.84, cfg=ClipGuardConfig(target_peak_frac=0.42))

    assert res.engaged is True
    assert res.clip_pct_pre > 40.0
    assert res.clip_pct_post == 0.0
    assert res.peak_post_fs_pct <= 42.05
    assert res.agc_backoff_db > 10.0
    assert np.isclose(res.effective_scale_lsb, 282.84 * res.gain_linear, rtol=1e-9)
    assert res.iq_i_pulse_major.shape == (64, 256)
    assert res.iq_packed_u32_pulse_major.shape == (256 * 64,)


def test_auto_stc_agc_clip_guard_passthrough_and_range_stc_mode() -> None:
    """Quiet signals pass through untouched (0 dB backoff); range_stc caps hot gates."""
    rng = np.random.default_rng(11)
    x_quiet = (rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))) * 500.0
    res_q = apply_auto_stc_agc_clip_guard(x_quiet, scale_lsb=200.0)
    assert res_q.engaged is False
    assert res_q.agc_backoff_db == 0.0
    assert res_q.gain_linear == 1.0
    assert res_q.clip_pct_post == 0.0

    # Range-STC mode on a spiked fast-time cube
    x_rc = np.zeros((128, 64), dtype=np.complex128)
    x_rc += (rng.standard_normal((128, 64)) + 1j * rng.standard_normal((128, 64))) * 100.0
    x_rc[20, :] += 1.2e6  # Single huge urban tower reflector
    x_fast = np.fft.ifft(x_rc, axis=0) * np.sqrt(128)
    res_stc = apply_auto_stc_agc_clip_guard(
        x_fast,
        scale_lsb=200.0,
        cfg=ClipGuardConfig(target_peak_frac=0.42, stc_mode="range_stc", range_stc_cap_cnr_db=60.0),
    )
    assert res_stc.clip_pct_post == 0.0
    assert res_stc.peak_post_fs_pct <= 42.05
    assert res_stc.range_stc_atten_db is not None
    assert float(res_stc.range_stc_atten_db[20]) > 10.0


@pytest.mark.parametrize("f_mod_hz", [2812.5, 2800.0])
def test_conjugate_phase_pm_notch_on_bin_and_off_bin(f_mod_hz: float) -> None:
    """PM spur (both exact-bin 2812.5 Hz and off-bin 2800.0 Hz + 2nd harmonic) cancels by > 30 dB."""
    prf = 30_000.0
    clut, noise, t_m = _synth_clutter_cube(n_range=64, m_pulses=64, prf_hz=prf, cnr_db=75.0, seed=101)
    beta1 = 2.0 * (10.0 ** (-44.0 / 20.0))  # -44 dBc fundamental
    beta2 = 2.0 * (10.0 ** (-55.0 / 20.0))  # -55 dBc 2nd harmonic
    pm = beta1 * np.sin(2.0 * np.pi * f_mod_hz * t_m + 0.65) + beta2 * np.sin(2.0 * np.pi * (2.0 * f_mod_hz) * t_m + 1.9)
    x_rc = clut * np.exp(1j * pm)[None, :] + noise

    res = apply_conjugate_phase_pm_notch(x_rc, cfg=PmSpurNotchConfig(prf_hz=prf))
    assert res.notch_engaged is True
    assert len(res.detected_spurs) >= 1
    sp0 = res.detected_spurs[0]
    assert abs(sp0.freq_hz - f_mod_hz) < 15.0
    assert sp0.pm_fraction > 0.98
    assert abs(sp0.balance_db) < 1.0
    assert abs(abs(sp0.product_phase_deg) - 180.0) < 8.0
    assert res.spur_suppression_db > 30.0


def test_negative_controls_reject_am_broadband_and_one_sided_targets() -> None:
    """Pure AM ripple, broadband wind-turbine flash, one-sided moving target, and noise-only MUST NOT notch."""
    prf = 30_000.0
    clut, noise, t_m = _synth_clutter_cube(n_range=64, m_pulses=64, prf_hz=prf, cnr_db=72.0, seed=202)
    cfg = PmSpurNotchConfig(prf_hz=prf)

    # 1) Pure AM spur (-40 dBc -> product_phase ~ 0 deg, PM_frac ~ 0%)
    x_am = clut * (1.0 + 0.02 * np.cos(2.0 * np.pi * 2800.0 * t_m + 0.4))[None, :] + noise
    r_am = apply_conjugate_phase_pm_notch(x_am, cfg=cfg)
    assert r_am.notch_engaged is False
    assert np.array_equal(r_am.x_rc_clean, x_am)
    assert any("non_pm_or_am_dominant" in c["reasons"] for c in r_am.rejected_candidates)

    # 2) Broadband wind-turbine blade flash (+/- 68 m/s) across 20 random seeds (0/20 false triggers!)
    freqs = np.fft.fftfreq(64, d=1.0 / prf)
    v_grid = np.abs(freqs) * (0.01817 / 2.0)
    b_psd = (v_grid <= 68.0).astype(np.float64)
    b_psd /= b_psd.sum()
    for seed_i in range(303, 323):
        rng = np.random.default_rng(seed_i)
        z_b = (rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))) / np.sqrt(2.0)
        x_turb = clut + np.fft.ifft(z_b * (64 * np.sqrt(b_psd)[None, :]), axis=1) * 50.0 + noise
        r_turb = apply_conjugate_phase_pm_notch(x_turb, cfg=cfg)
        assert r_turb.notch_engaged is False, f"Broadband turbine false-triggered on seed {seed_i}"
        assert np.array_equal(r_turb.x_rc_clean, x_turb)

    # 3) One-sided moving target in clean clutter (huge |bal| >> 10 dB)
    x_tgt = clut + noise
    a_t = (10.0 ** (35.0 / 20.0)) / np.sqrt(64)
    x_tgt[20, :] += a_t * np.exp(1j * (2.0 * np.pi * 2812.5 * t_m + 0.9))
    r_tgt = apply_conjugate_phase_pm_notch(x_tgt, cfg=cfg)
    assert r_tgt.notch_engaged is False
    assert np.array_equal(r_tgt.x_rc_clean, x_tgt)

    # 4) Thermal noise only (no clutter)
    r_noise = apply_conjugate_phase_pm_notch(noise, cfg=cfg)
    assert r_noise.notch_engaged is False
    assert np.array_equal(r_noise.x_rc_clean, noise)


def test_moving_target_safety_including_cofrequency_same_gate() -> None:
    """Off-spur and co-frequency (+2.81 kHz) targets survive with < 0.5 dB loss — even in same clutter gate!"""
    prf = 30_000.0
    clut, noise, t_m = _synth_clutter_cube(n_range=64, m_pulses=64, prf_hz=prf, cnr_db=75.0, seed=404)
    # Zero clutter in bin 50 to test a clutter-free target bin too
    clut[50, :] = 0.0
    beta1 = 2.0 * (10.0 ** (-44.0 / 20.0))
    pm = beta1 * np.sin(2.0 * np.pi * 2800.0 * t_m + 1.1)
    x_base = clut * np.exp(1j * pm)[None, :] + noise

    # Inject 3 targets:
    #   T1 (bin 10, off-spur +6562.5 Hz) inside clutter
    #   T2 (bin 30, CO-FREQUENCY +2812.5 Hz) inside heavy 75 dB clutter gate!
    #   T3 (bin 50, CO-FREQUENCY +2812.5 Hz) in clutter-free gate
    a_t = (10.0 ** (42.0 / 20.0)) / np.sqrt(64)
    s1 = a_t * np.exp(1j * (2.0 * np.pi * 6562.5 * t_m + 0.3))
    s2 = a_t * np.exp(1j * (2.0 * np.pi * 2812.5 * t_m + 1.7))
    s3 = a_t * np.exp(1j * (2.0 * np.pi * 2812.5 * t_m + 2.4))

    x_rc = x_base.copy()
    x_rc[10, :] += s1
    x_rc[30, :] += s2
    x_rc[50, :] += s3

    res = apply_conjugate_phase_pm_notch(x_rc, cfg=PmSpurNotchConfig(prf_hz=prf))
    assert res.notch_engaged is True
    assert res.spur_suppression_db > 30.0

    # Measure exact matched-filter target SNR loss against clean truth
    w = np.hanning(64)
    def peak_db(row: np.ndarray, bin_idx: int) -> float:
        spec = np.fft.fft(row * w)
        return float(10.0 * np.log10(max(abs(spec[bin_idx]) ** 2, 1e-30)))

    # Reference power of each target without PM spur (clean clutter + target + noise)
    x_clean_ref = clut + noise
    x_clean_ref[10, :] += s1
    x_clean_ref[30, :] += s2
    x_clean_ref[50, :] += s3

    loss_t1 = abs(peak_db(res.x_rc_clean[10], 14) - peak_db(x_clean_ref[10], 14))
    loss_t2 = abs(peak_db(res.x_rc_clean[30], 6) - peak_db(x_clean_ref[30], 6))
    loss_t3 = abs(peak_db(res.x_rc_clean[50], 6) - peak_db(x_clean_ref[50], 6))
    assert loss_t1 < 0.05
    assert loss_t2 < 0.25
    assert loss_t3 == 0.0  # Clutter-free gate literally untouched bit-for-bit!


def test_branch_a_wrappers_and_torrance_real_dem_integration() -> None:
    """Verify fast-IQ/RC wrappers and Torrance 8 deg end-to-end mitigation + PL CA-CFAR."""
    tgts = [
        MovingTarget("Inbound-UAS (-58 m/s)", 2460.0, -58.0, 44.0),
        MovingTarget("Outbound-Aircraft (+82 m/s)", 3680.0, +82.0, 44.0),
    ]
    cfg_b = MonostaticRadarConfig(n_range=256, m_pulses=64, enable_stc_agc=True, enable_pm_spur_notch=False)
    cfg_c = MonostaticRadarConfig(n_range=256, m_pulses=64, enable_stc_agc=True, enable_pm_spur_notch=True)

    res_b = simulate_tower_clutter_cpi("torrance_rooftop", 8.0, cfg=cfg_b, targets=tgts, seed=20261203)
    res_c = simulate_tower_clutter_cpi("torrance_rooftop", 8.0, cfg=cfg_c, targets=tgts, seed=20261203)

    assert res_b.diagnostics["pm_spur_notch"] is None
    assert res_c.diagnostics["pm_spur_notch"] is not None
    assert res_c.diagnostics["pm_spur_notch"]["engaged"] is True
    assert res_c.diagnostics["pm_spur_notch"]["spur_suppression_db"] > 25.0
    assert res_c.diagnostics["adc_clip_pct"] == 0.0

    # PL fixed-point pipeline check: Stage B has spur false alarms, Stage C eliminates all of them
    pl_b = run_rdm_pipeline_fixed(res_b.iq_i_pulse_major, res_b.iq_q_pulse_major, win_doppler_en=True, alpha_q8=3200)
    pl_c = run_rdm_pipeline_fixed(res_c.iq_i_pulse_major, res_c.iq_q_pulse_major, win_doppler_en=True, alpha_q8=3200)
    spur_fa_b = [d for d in pl_b.detections if d["cut_power"] >= 16 and d["doppler_bin"] in (5, 6, 7, 57, 58, 59)]
    spur_fa_c = [d for d in pl_c.detections if d["cut_power"] >= 16 and d["doppler_bin"] in (5, 6, 7, 57, 58, 59)]
    assert len(spur_fa_b) >= 2
    assert len(spur_fa_c) == 0

    # Also verify standalone fast-IQ and RC wrappers produce 0% clip and > 30 dB suppression
    clut, noise, t_m = _synth_clutter_cube(n_range=64, m_pulses=64, prf_hz=30_000.0, cnr_db=75.0, seed=505)
    pm = (2.0 * 10.0 ** (-44.0 / 20.0)) * np.sin(2.0 * np.pi * 2800.0 * t_m + 0.5)
    x_rc = clut * np.exp(1j * pm)[None, :] + noise
    out_rc = mitigate_branch_a_from_rc(x_rc, scale_lsb=282.84)
    assert out_rc.clip_guard.clip_pct_post == 0.0
    assert out_rc.clip_guard.peak_post_fs_pct <= 42.05
    assert out_rc.pm_notch.spur_suppression_db > 30.0

    x_fast = np.fft.ifft(x_rc, axis=0) * np.sqrt(64) * 282.84
    out_fast = mitigate_branch_a_from_fast_iq(x_fast, scale_lsb=282.84)
    assert out_fast.clip_guard.clip_pct_post == 0.0
    assert out_fast.pm_notch.spur_suppression_db > 30.0


def test_deep_doppler_windows_sidelobes_and_metrics() -> None:
    """Verify -92 dB Blackman-Harris, Taylor(-35 dB), Hann, and Rect spectral figures of merit."""
    bh = get_doppler_window(1024, "blackman_harris_92")
    assert bh.name == "blackman_harris_92"
    assert bh.weights.shape == (1024,)
    assert bh.peak_sidelobe_db <= -91.5
    assert 1.95 <= bh.enbw_bins <= 2.05
    assert 1.80 <= bh.mainlobe_3db_bins <= 2.00
    assert 0.35 <= bh.coherent_gain <= 0.37

    tay = get_doppler_window(1024, "taylor_35")
    assert tay.name == "taylor_35"
    assert -36.0 <= tay.peak_sidelobe_db <= -34.0
    assert 1.15 <= tay.enbw_bins <= 1.35

    hn = get_doppler_window(1024, "hann")
    assert hn.peak_sidelobe_db <= -31.0
    assert 1.45 <= hn.enbw_bins <= 1.55

    rc = get_doppler_window(1024, "rect")
    assert rc.enbw_bins == pytest.approx(1.0, abs=1e-4)
    assert rc.peak_sidelobe_db <= -13.0


def test_mask_aware_vs_naive_cfar_eliminates_dc_edge_leakage() -> None:
    """Mask-aware CA/GO-CFAR excludes +75 dB DC clutter from training cells; naive CFAR blinds slow edge target."""
    rng = np.random.default_rng(777)
    p = rng.exponential(1.0, size=(64, 128))
    dc_mask = np.zeros(128, dtype=bool)
    dc_mask[60:69] = True
    p[:, 64] = 3.0e7  # +75 dB stationary DC clutter peak inside blanked zone
    p[32, 70] = 250.0  # +24 dB slow target 2 bins outside DC-zone edge

    naive_ca = ca_cfar_2d_mask_aware(p, dc_mask, alpha=12.5, g_r=1, g_d=2, t_r=3, t_d=4, mask_aware=False)
    ma_ca = ca_cfar_2d_mask_aware(p, dc_mask, alpha=12.5, g_r=1, g_d=2, t_r=3, t_d=4, mask_aware=True)
    ma_go = go_cfar_2d_mask_aware(p, dc_mask, alpha=12.5, g_r=1, g_d=2, t_r=3, t_d=4, mask_aware=True)

    # Naive CFAR ingests DC peak into training -> noise_est explodes and target is missed
    assert naive_ca.noise_est[32, 70] > 1.0e5
    assert bool(naive_ca.det_mask[32, 70]) is False

    # Mask-aware CA and GO exclude DC bins from training -> clean ~1.0 floor and target detected
    assert 0.4 <= ma_ca.noise_est[32, 70] <= 2.5
    assert bool(ma_ca.det_mask[32, 70]) is True
    assert bool(ma_go.det_mask[32, 70]) is True

    # Zero detections permitted inside the blanked DC zone
    assert not np.any(ma_ca.det_mask[:, dc_mask])
    assert not np.any(ma_go.det_mask[:, dc_mask])


def test_nomti_high_dr_mdv_reduction_cint32_parity_and_fixed18_cliff() -> None:
    """Verify No-MTI BH-92 + Mask-Aware + Branch A beats 3P-MTI on slow target, matches cint32, and exposes fixed18 cliff."""
    m = 512
    cfg_b = MonostaticRadarConfig(
        n_range=128,
        m_pulses=m,
        prf_hz=30_000.0,
        lo_pn_10khz_dbc_hz=-102.0,
        enable_icm_sway=True,
        enable_k_dist=True,
        enable_stc_agc=True,
    )
    sim = simulate_tower_clutter_cpi("torrance_rooftop", 8.0, cfg=cfg_b, seed=20261203, doppler_window="blackman_harris")
    x_rc = np.fft.fft(sim.iq_fast_slow_c64.astype(np.complex128), axis=0) / np.sqrt(128.0)
    t_m = np.arange(m, dtype=np.float64) * cfg_b.pri_s
    # Apply realistic fractional-bin rooftop sway (0.18 m/s) + inject slow UAS (+8.5 m/s) in peak clutter gate
    x_rc = x_rc * np.exp(1j * 2.0 * np.pi * (-2.0 * 0.18 / cfg_b.wavelength_m) * t_m)[None, :]
    pk_r = int(np.argmax(sim.cnr_profile_db))
    v_slow = 8.5
    x_rc[pk_r, :] += (np.sqrt(10.0 ** (22.0 / 10.0)) / np.sqrt(m)) * np.exp(
        1j * (2.0 * np.pi * (-2.0 * v_slow / cfg_b.wavelength_m) * t_m + 0.4)
    )

    res_mti = process_nomti_high_dr_rdm(
        x_rc,
        NoMtiProcessorConfig(
            enable_mti=True, doppler_window="taylor_35", precision="fp32",
            enable_pm_notch=False, dc_zone_half_mps=0.0, mask_aware_cfar=False, g_d=3, t_d=8,
        ),
    )
    res_fp32 = process_nomti_high_dr_rdm(
        x_rc,
        NoMtiProcessorConfig(
            enable_mti=False, doppler_window="blackman_harris_92", precision="fp32",
            enable_pm_notch=True, dc_zone_half_mps=5.5, mask_aware_cfar=True, g_d=3, t_d=8,
        ),
    )
    res_cint32 = process_nomti_high_dr_rdm(
        x_rc,
        NoMtiProcessorConfig(
            enable_mti=False, doppler_window="blackman_harris_92", precision="cint32",
            enable_pm_notch=True, dc_zone_half_mps=5.5, mask_aware_cfar=True, g_d=3, t_d=8,
        ),
    )
    res_fixed18 = process_nomti_high_dr_rdm(
        x_rc,
        NoMtiProcessorConfig(
            enable_mti=False, doppler_window="blackman_harris_92", precision="fixed18",
            enable_pm_notch=True, dc_zone_half_mps=5.5, mask_aware_cfar=True, g_d=3, t_d=8,
        ),
    )

    d_idx = int(np.argmin(np.abs(res_fp32.vel_axis_mps - v_slow)))
    assert not bool(res_mti.cfar.det_mask[pk_r, d_idx - 1 : d_idx + 2].any())
    assert bool(res_fp32.cfar.det_mask[pk_r, d_idx - 1 : d_idx + 2].any())
    assert bool(res_cint32.cfar.det_mask[pk_r, d_idx - 1 : d_idx + 2].any())

    # Huge slow-target SNR gain vs 3-pulse MTI + >30 dB Branch A PM-spur suppression under fractional sway
    assert res_fp32.rdm_db_rel_noise[pk_r, d_idx] - res_mti.rdm_db_rel_noise[pk_r, d_idx] > 25.0
    assert res_fp32.pm_notch is not None and res_fp32.pm_notch.notch_engaged is True
    assert res_fp32.pm_notch.spur_suppression_db > 30.0

    # Versal cint32 AIE-ML matches FP32 within < 0.05 dB
    assert abs(float(res_cint32.rdm_db_rel_noise[pk_r, d_idx]) - float(res_fp32.rdm_db_rel_noise[pk_r, d_idx])) < 0.05

    # XCZU1CG 18-bit fixed-point without MTI suffers severe truncation zero-bin collapse
    assert float(res_fixed18.diagnostics["zero_bin_frac"]) > 0.25


def test_compute_mti_vs_nomti_mdv_metrics_and_dc_mask() -> None:
    """Verify MDV reduction helper and DC-zone mask geometry."""
    v = np.array([2.0, 5.0, 6.0, 10.0, 20.0, 30.0, 40.0])
    dc = build_dc_zone_mask(v, 5.5)
    assert list(dc) == [True, True, False, False, False, False, False]

    pd_mti = np.array([0.0, 0.0, 0.0, 0.0, 0.2, 0.8, 1.0])
    pd_nomti = np.array([0.0, 0.0, 0.9, 1.0, 1.0, 1.0, 1.0])
    snr_mti = np.array([-30.0, -25.0, -20.0, -14.0, -2.0, 8.0, 15.0])
    snr_nomti = np.array([20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0])
    m = compute_mti_vs_nomti_mdv_metrics(v, pd_mti, pd_nomti, snr_mti, snr_nomti, dc_zone_half_mps=5.5)
    assert 60.0 <= m["mti_analytic_v_loss_3db_mps"] <= 64.0
    assert 38.0 <= m["mti_analytic_v_loss_10db_mps"] <= 41.0
    assert m["mdv50_reduction_factor"] > 4.0
    assert m["delta_mdv50_mps"] > 18.0
    assert m["slow_uas_band_3_15_mps"]["snr_gain_db"] > 35.0


def test_multiharmonic_pm_notch_clears_fundamental_and_2nd_harmonic_in_torrance_m1024() -> None:
    """In M=1024 Torrance clutter, BOTH f_m (+-2.81 kHz) AND 2*f_m (+-5.62 kHz) clear to 0 CFAR detections."""
    cfg = MonostaticRadarConfig(
        n_range=256,
        m_pulses=1024,
        prf_hz=30_000.0,
        enable_icm_sway=True,
        enable_k_dist=True,
        enable_confusers=False,
        enable_stc_agc=True,
        enable_pm_spur_notch=False,
        static_texture_seed=7777,
    )
    tgts = [MovingTarget("Slow-Hover UAS (+7.0 m/s)", 4190.0, +7.0, 22.0)]
    sim = simulate_tower_clutter_cpi(
        "torrance_rooftop", 8.0, cfg=cfg, targets=tgts, seed=20261203, doppler_window="blackman_harris"
    )
    x_rc = np.fft.fft(sim.iq_fast_slow_c64.astype(np.complex128), axis=0) / np.sqrt(256.0)

    res_off = process_nomti_high_dr_rdm(
        x_rc,
        NoMtiProcessorConfig(
            enable_mti=False, doppler_window="blackman_harris_92", enable_pm_notch=False,
            dc_zone_half_mps=5.5, mask_aware_cfar=True, cfar_alpha=15.0, g_d=3, t_d=8,
        ),
    )
    res_on = process_nomti_high_dr_rdm(
        x_rc,
        NoMtiProcessorConfig(
            enable_mti=False, doppler_window="blackman_harris_92", enable_pm_notch=True,
            dc_zone_half_mps=5.5, mask_aware_cfar=True, cfar_alpha=15.0, g_d=3, t_d=8,
        ),
    )

    assert res_on.pm_notch is not None and res_on.pm_notch.notch_engaged is True
    orders = [s.harmonic_order for s in res_on.pm_notch.detected_spurs]
    assert 1 in orders and 2 in orders
    assert res_on.pm_notch.harmonic_suppression_db[1] > 30.0
    assert res_on.pm_notch.harmonic_suppression_db[2] > 20.0
    assert res_on.pm_notch.post_diagnostics["harmonics_notched"] == [2]
    assert res_on.pm_notch.post_diagnostics["n_spurs_notched"] >= 2

    # Both +-25.5 m/s (+-2.81 kHz) and +-50.8 m/s (+-5.62 kHz) spur columns drop to 0 CFAR detections
    v = res_on.vel_axis_mps
    r_km = sim.range_axis_m / 1e3
    f1_off = sum(1 for d in res_off.cfar.detections if abs(abs(v[d["doppler_bin"]]) - 25.43) <= 1.2)
    f2_off = sum(1 for d in res_off.cfar.detections if abs(abs(v[d["doppler_bin"]]) - 50.86) <= 1.2)
    f1_on = sum(1 for d in res_on.cfar.detections if abs(abs(v[d["doppler_bin"]]) - 25.43) <= 1.2)
    f2_on = sum(1 for d in res_on.cfar.detections if abs(abs(v[d["doppler_bin"]]) - 50.86) <= 1.2)
    assert f1_off >= 20
    assert f2_off >= 6
    assert f1_on == 0
    assert f2_on == 0

    # Slow +7.0 m/s UAS stays cleanly locked after multi-harmonic notching
    uas_hits = [
        d for d in res_on.cfar.detections
        if abs(r_km[d["range_bin"]] - 4.19) <= 0.08 and abs(v[d["doppler_bin"]] - 7.0) <= 0.8
    ]
    assert len(uas_hits) >= 1


def test_cofrequency_moving_target_safe_at_fundamental_and_2nd_harmonic() -> None:
    """Real moving targets at BOTH f_m (+2.81 kHz) AND 2*f_m (+5.62 kHz) suffer < 0.2 dB SNR loss."""
    prf = 30_000.0
    for m_val in (64, 1024):
        clut, noise, t_m = _synth_clutter_cube(n_range=64, m_pulses=m_val, prf_hz=prf, cnr_db=75.0, seed=606 + m_val)
        clut[55, :] = 0.0
        f_m = 2800.0
        beta1 = 2.0 * (10.0 ** (-44.0 / 20.0))
        beta2 = 2.0 * (10.0 ** (-55.0 / 20.0))
        pm = beta1 * np.sin(2.0 * np.pi * f_m * t_m + 0.5) + beta2 * np.sin(2.0 * np.pi * (2.0 * f_m) * t_m + 1.4)

        df = prf / m_val
        k1 = int(round(f_m / df))
        k2 = int(round((2.0 * f_m) / df))
        a_t = (10.0 ** (40.0 / 20.0)) / np.sqrt(m_val)
        s1 = a_t * np.exp(1j * (2.0 * np.pi * (k1 * df) * t_m + 0.7))
        s2 = a_t * np.exp(1j * (2.0 * np.pi * (k2 * df) * t_m + 1.9))
        s3 = a_t * np.exp(1j * (2.0 * np.pi * (k2 * df) * t_m + 2.6))

        x_ref = clut + noise
        x_ref[20, :] += s1
        x_ref[40, :] += s2
        x_ref[55, :] += s3

        x_in = clut * np.exp(1j * pm)[None, :] + noise
        x_in[20, :] += s1
        x_in[40, :] += s2
        x_in[55, :] += s3

        res = apply_conjugate_phase_pm_notch(x_in, cfg=PmSpurNotchConfig(prf_hz=prf))
        assert res.notch_engaged is True
        assert [s.harmonic_order for s in res.detected_spurs] == [1, 2]
        assert res.harmonic_suppression_db[1] > 30.0
        assert res.harmonic_suppression_db[2] > 20.0

        w = np.hanning(m_val)
        def peak_db(row: np.ndarray, k_bin: int, win: np.ndarray = w) -> float:
            spec = np.fft.fft(row * win)
            return float(10.0 * np.log10(max(abs(spec[k_bin]) ** 2, 1e-30)))

        loss_f1 = abs(peak_db(res.x_rc_clean[20], k1) - peak_db(x_ref[20], k1))
        loss_2f1 = abs(peak_db(res.x_rc_clean[40], k2) - peak_db(x_ref[40], k2))
        loss_2f1_free = abs(peak_db(res.x_rc_clean[55], k2) - peak_db(x_ref[55], k2))
        assert loss_f1 < 0.2
        assert loss_2f1 < 0.2
        assert loss_2f1_free == 0.0


def test_harmonic_nyquist_folding_third_harmonic_and_zero_false_harmonics() -> None:
    """Verify Nyquist-folded 2*f_m, 3rd harmonic cancellation, and 0 false harmonic notches when beta2=0."""
    prf = 30_000.0
    clut, noise, t_m = _synth_clutter_cube(n_range=64, m_pulses=512, prf_hz=prf, cnr_db=75.0, seed=717)
    beta1 = 2.0 * (10.0 ** (-44.0 / 20.0))
    beta2 = 2.0 * (10.0 ** (-55.0 / 20.0))
    beta3 = 2.0 * (10.0 ** (-60.0 / 20.0))

    # 1) Nyquist-folded 2*f_m: f1 = 8500 Hz -> 2*f1 = 17000 Hz aliases to 13000 Hz at PRF=30 kHz
    pm_fold = beta1 * np.sin(2.0 * np.pi * 8500.0 * t_m + 0.4) + beta2 * np.sin(2.0 * np.pi * 17000.0 * t_m + 1.1)
    r_fold = apply_conjugate_phase_pm_notch(clut * np.exp(1j * pm_fold)[None, :] + noise, cfg=PmSpurNotchConfig(prf_hz=prf))
    assert [s.harmonic_order for s in r_fold.detected_spurs] == [1, 2]
    assert abs(r_fold.detected_spurs[0].freq_hz - 8500.0) < 10.0
    assert abs(r_fold.detected_spurs[1].freq_hz - 13000.0) < 10.0
    assert r_fold.harmonic_suppression_db[2] > 20.0

    # 2) Full 3-harmonic cancellation (f_m + 2*f_m + 3*f_m)
    f1 = 2800.0
    pm_3h = (
        beta1 * np.sin(2.0 * np.pi * f1 * t_m + 0.4)
        + beta2 * np.sin(2.0 * np.pi * (2.0 * f1) * t_m + 1.1)
        + beta3 * np.sin(2.0 * np.pi * (3.0 * f1) * t_m + 2.3)
    )
    r_3h = apply_conjugate_phase_pm_notch(clut * np.exp(1j * pm_3h)[None, :] + noise, cfg=PmSpurNotchConfig(prf_hz=prf))
    assert [s.harmonic_order for s in r_3h.detected_spurs] == [1, 2, 3]
    assert r_3h.post_diagnostics["harmonics_notched"] == [2, 3]
    assert r_3h.harmonic_suppression_db[3] > 15.0

    # 3) Fundamental-only PM spur (beta2=beta3=0) across 10 seeds -> 0 false harmonic notches
    for seed_i in range(800, 810):
        c_i, n_i, t_i = _synth_clutter_cube(n_range=64, m_pulses=512, prf_hz=prf, cnr_db=72.0, seed=seed_i)
        pm_1 = beta1 * np.sin(2.0 * np.pi * f1 * t_i + 0.3 * seed_i)
        r_1 = apply_conjugate_phase_pm_notch(c_i * np.exp(1j * pm_1)[None, :] + n_i, cfg=PmSpurNotchConfig(prf_hz=prf))
        assert [s.harmonic_order for s in r_1.detected_spurs] == [1]
        assert r_1.post_diagnostics["harmonics_notched"] == []
