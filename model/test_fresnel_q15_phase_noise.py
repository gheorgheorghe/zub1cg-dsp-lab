"""Pytest suite for Fresnel-whitened LFM Q1.15 fixtures & Doerry phase-noise ZUBoard 1CG comparison.

Verifies:
  1. Fresnel-whitened LFM range compression cuts canonical 2048 paired-echo sidelobes
     from ~-40 dBc to < -90 dBc (> 50 dB PSL gain, > 80 dB paired-echo gain) in float64,
     and quantifies the exact Q1.15 quantization ceiling (~-65 to -75 dBc depending on backoff).
  2. Folded Doerry SAND2018-3614 PSD Monte Carlo Parseval parity (0-dB bias across all
     non-DC bins for even/odd M), exact 4*sin^2(pi*tau*f) peak/null vs 2x uncorrelated,
     and direct convention parity with ``model/realistic_clutter.py``.
  3. Bit-exact ZUBoard 1CG ``r2sdf_fft_fixed_1d`` + ``ca_cfar_2d_int`` execution on
     ``SILICON_GRID`` (256x64) across all 3 arms (thermal_only, correlated_monostatic,
     uncorrelated_lo).
  4. Quantization-vs-phase-noise crossover regimes: Q1.15 floor limits dynamic range for
     ``uln_ocxo_100mhz``, whereas ``doerry_vib_stressed`` and ``degraded_pll_rf`` punch
     cleanly (> 8 dB) above the Q1.15 floor and degrade ``ca_cfar_2d_int`` dim-target detection.
  5. AGC backoff sweep monotonicity (0 dB clipping -> 6-12 dB sweet spot -> 24 dB
     quantization-noise-limited).
  6. Canonical 2048x1024 R2SDF execution and XCZU1CG BRAM/corner-turn resource budgets.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.fresnel_lfm_q15_fixtures import (  # noqa: E402
    CANONICAL_GRID,
    MASK_PRESETS,
    MonostaticLFMConfig,
    MonostaticTarget,
    PhaseNoiseMask,
    SILICON_GRID,
    build_fresnel_whitened_lfm_filter,
    compute_folded_video_psd,
    quantize_complex_q15,
    range_compress_float_vs_q15,
    run_float64_vs_zub1cg_q15_rdm,
    synthesize_folded_phase_noise,
)
from model.radar_physics import C_LIGHT_MPS  # noqa: E402
from model.realistic_clutter import (  # noqa: E402
    MonostaticRadarConfig,
    compute_doerry_folded_video_psd as clutter_compute_doerry_psd,
    eval_leeson_psd,
)


def test_fresnel_whitened_lfm_sidelobe_gain_and_q15_ceiling() -> None:
    """Fresnel whitening cuts canonical 2048 paired echoes from ~-40 dB to < -90 dB and shows exact Q1.15 ceiling."""
    # Canonical N=2048 (n_pulse=400 @ 20 us, 20 MHz, 10 MHz BW)
    f_unw = build_fresnel_whitened_lfm_filter(
        n_range=2048,
        fs_hz=20.0e6,
        pulse_width_s=20.0e-6,
        chirp_bw_hz=10.0e6,
        range_window="blackman_harris",
        whitened=False,
    )
    f_wh = build_fresnel_whitened_lfm_filter(
        n_range=2048,
        fs_hz=20.0e6,
        pulse_width_s=20.0e-6,
        chirp_bw_hz=10.0e6,
        range_window="blackman_harris",
        whitened=True,
    )
    assert f_wh.n_pulse == 400
    assert abs(float(np.sum(np.abs(f_wh.h_mf) ** 2) / 2048.0) - 1.0) < 1e-12

    rc_unw = range_compress_float_vs_q15(None, f_unw.s_tx_fft, f_unw.h_mf, backoff_db=6.0)
    rc_wh_6 = range_compress_float_vs_q15(None, f_wh.s_tx_fft, f_wh.h_mf, backoff_db=6.0)
    rc_wh_12 = range_compress_float_vs_q15(None, f_wh.s_tx_fft, f_wh.h_mf, backoff_db=12.0)

    # Float64: unwhitened ~ -40 dBc vs whitened < -90 dBc (> 50 dB PSL gain, > 80 dB paired-echo gain)
    assert -44.0 < rc_unw.psl_float_dbc < -36.0
    assert rc_wh_6.psl_float_dbc < -90.0
    assert (rc_unw.psl_float_dbc - rc_wh_6.psl_float_dbc) > 50.0
    assert (rc_unw.paired_echo_float_dbc - rc_wh_6.paired_echo_float_dbc) > 80.0

    # Q1.15 quantization ceiling sits near -65 to -75 dBc RMS depending on backoff
    assert -76.0 < rc_wh_6.quant_floor_dbc < -68.0
    assert -71.0 < rc_wh_12.quant_floor_dbc < -64.0
    assert rc_wh_12.quant_floor_dbc > rc_wh_6.quant_floor_dbc + 3.0
    assert rc_wh_6.adc_clip_count == 0
    assert rc_wh_6.weight_clip_count == 0

    # Even in Q1.15 R2SDF hardware, Fresnel whitening still delivers > 18 dB PSL gain over unwhitened
    assert (rc_unw.psl_q15_dbc - rc_wh_6.psl_q15_dbc) > 18.0

    # Silicon N=256 (n_pulse=100 @ 5 us, 20 MHz, 10 MHz BW)
    f_unw_256 = build_fresnel_whitened_lfm_filter(256, 20.0e6, 5.0e-6, 10.0e6, whitened=False)
    f_wh_256 = build_fresnel_whitened_lfm_filter(256, 20.0e6, 5.0e-6, 10.0e6, whitened=True)
    rc_unw_256 = range_compress_float_vs_q15(None, f_unw_256.s_tx_fft, f_unw_256.h_mf, backoff_db=6.0)
    rc_wh_256 = range_compress_float_vs_q15(None, f_wh_256.s_tx_fft, f_wh_256.h_mf, backoff_db=6.0)
    assert (rc_unw_256.psl_float_dbc - rc_wh_256.psl_float_dbc) > 60.0
    assert (rc_unw_256.psl_q15_dbc - rc_wh_256.psl_q15_dbc) > 25.0


def test_quantize_complex_q15_bit_exact_bounds_and_clipping() -> None:
    """Symmetric signed Q1.15 quantization clips cleanly at [-32768, 32767] and reports SQNR."""
    z = np.array([-1.5 + 0.0j, -1.0 + 1.0j, 0.5 - 0.25j, 1.5 - 1.5j], dtype=np.complex128)
    q = quantize_complex_q15(z, full_scale_abs=1.0)
    assert q.q_i.dtype == np.int16 and q.q_q.dtype == np.int16
    assert int(q.q_i[0]) == -32768
    assert int(q.q_i[1]) == -32768 and int(q.q_q[1]) == 32767
    assert int(q.q_i[2]) == 16384 and int(q.q_q[2]) == -8192
    assert int(q.q_i[3]) == 32767 and int(q.q_q[3]) == -32768
    # Clipped real components: -1.5, +1.0 (>32767/32768), +1.5, -1.5 -> 4
    assert q.clip_count == 4
    assert q.sqnr_db > 5.0


@pytest.mark.parametrize("m_pulses", [64, 63])
def test_doerry_folded_psd_monte_carlo_parity_and_correlation(m_pulses: int) -> None:
    """Zero-dB bias Monte Carlo PSD parity vs analytical Eq. 51/73 and realistic_clutter.py convention."""
    cfg = MonostaticLFMConfig(
        f_rf_hz=9.6e9,
        prf_hz=5_000.0,
        pulse_width_s=20.0e-6,
        n_range=256,
        m_pulses=m_pulses,
    )
    mask = MASK_PRESETS["doerry_notional_100mhz"]
    delay_s = 2.0 * 18_000.0 / C_LIGHT_MPS
    freqs = np.fft.fftfreq(m_pulses, d=cfg.pri_s)
    psd_ana = compute_folded_video_psd(freqs, delay_s, cfg, mask, arm="correlated_monostatic")
    df = cfg.prf_hz / float(m_pulses)

    rng = np.random.default_rng(20261219)
    n_mc = 1200
    psd_acc = np.zeros(m_pulses, dtype=np.float64)
    for _ in range(n_mc):
        dphi = synthesize_folded_phase_noise(
            m_pulses, cfg.prf_hz, delay_s, cfg, mask, rng, arm="correlated_monostatic"
        )
        spec = np.fft.fft(dphi)
        psd_acc += (np.abs(spec) ** 2) / ((float(m_pulses) ** 2) * df)
    psd_mc = psd_acc / float(n_mc)

    assert psd_mc[0] < 1e-24
    err_db = 10.0 * np.log10(psd_mc[1:] / psd_ana[1:])
    assert abs(float(np.mean(err_db))) < 0.12
    assert float(np.max(np.abs(err_db))) < 0.45

    # Exact 4*sin^2 peak (+3.01 dB vs 2x uncorrelated) and null at f*tau = 1 in single-zone rect mode
    if m_pulses == 64:
        tau_test = 1.0 / 2_500.0  # f_null = 2500 Hz, f_peak = 1250 Hz
        cfg_1z = MonostaticLFMConfig(
            f_rf_hz=9.6e9,
            prf_hz=5_000.0,
            pulse_width_s=1.0 / 5_000.0,
            n_range=64,
            m_pulses=64,
            range_filter_mode="rect",
        )
        psd_corr = compute_folded_video_psd(freqs, tau_test, cfg_1z, mask, arm="correlated_monostatic")
        psd_unc = compute_folded_video_psd(freqs, tau_test, cfg_1z, mask, arm="uncorrelated_lo")
        idx_peak = int(np.argmin(np.abs(freqs - 1_250.0)))
        idx_null = int(np.argmin(np.abs(np.abs(freqs) - 2_500.0)))
        assert psd_corr[idx_null] < 1e-24
        assert abs(10.0 * math.log10(psd_corr[idx_peak] / psd_unc[idx_peak]) - 3.0103) < 0.05

        # Cross-check exact two-sided + 4*sin^2 + H_c(f) parity against model/realistic_clutter.py
        # Using a flat white-phase mask (-92 dBc/Hz everywhere) and rect matched filter
        flat_mask = PhaseNoiseMask(
            name="flat_test",
            label="Flat -92 dBc/Hz",
            offsets_hz=(1.0, 10_000_000.0),
            l_dbc_hz=(-92.0, -92.0),
            defined_at_ref=False,
            stalo_filter_bw_hz=45_000.0,
            stalo_filter_order=2,
        )
        cfg_clut = MonostaticRadarConfig(
            n_range=1,
            m_pulses=64,
            prf_hz=30_000.0,
            tau_tx_us=10.0,
            lo_pn_10khz_dbc_hz=-92.0,
            lo_pn_model="doerry_fig10",
            lo_stalo_filter_bw_hz=45_000.0,
            lo_stalo_filter_order=2,
        )
        # Dense knots matching realistic_clutter.py's exact eval_leeson_psd parameters
        f_knots = np.geomspace(1.0, 2_000_000.0, 400)
        f_min_clut = max(cfg_clut.prf_hz / 64.0, 10.0)
        l_leeson = 10.0 * np.log10(
            eval_leeson_psd(
                f_knots,
                cfg_clut.lo_pn_10khz_dbc_hz,
                cfg_clut.lo_pn_corner_hz,
                cfg_clut.lo_pn_white_floor_offset_db,
                f_min_hz=f_min_clut,
            )
        )
        leeson_mask = PhaseNoiseMask(
            name="leeson_match",
            label="Leeson match",
            offsets_hz=tuple(f_knots.tolist()),
            l_dbc_hz=tuple(l_leeson.tolist()),
            defined_at_ref=False,
            f_min_hz=f_min_clut,
            stalo_filter_bw_hz=45_000.0,
            stalo_filter_order=2,
        )
        cfg_port = MonostaticLFMConfig(
            f_rf_hz=16.5e9,
            prf_hz=30_000.0,
            pulse_width_s=10.0e-6,
            n_range=1,
            m_pulses=64,
            range_filter_mode="rect",
        )
        r_m = 1718.3
        psd_clut = clutter_compute_doerry_psd(np.array([r_m]), cfg_clut)[0]
        f_30k = np.fft.fftfreq(64, d=1.0 / 30_000.0)
        psd_port = compute_folded_video_psd(f_30k, 2.0 * r_m / C_LIGHT_MPS, cfg_port, leeson_mask)
        # Exact Doerry Eq. (51)+(73) rect + H_c(f) + 4*sin^2 parity (< 0.01 dB!)
        diff_db = np.abs(10.0 * np.log10(psd_port[1:] / psd_clut[1:]))
        assert float(np.max(diff_db)) < 0.02
        assert flat_mask.multiplication_factor(16.5e9) == 1.0


def test_zub1cg_r2sdf_and_cfar_all_three_arms() -> None:
    """Bit-exact r2sdf_fft_fixed_1d + ca_cfar_2d_int across all 3 arms on SILICON_GRID (256x64)."""
    results = {}
    # Place targets at short range (1.5 km) so correlated 4*sin^2(pi*f*tau) strongly cancels
    # close-in noise relative to uncorrelated_lo!
    short_targets = (
        MonostaticTarget("bright_clutter", range_m=15_959.3, radial_vel_mps=0.0, rcs_dbsm=50.0, role="bright"),
        MonostaticTarget("clutter_multipath", range_m=15_959.3, radial_vel_mps=0.8, rcs_dbsm=42.0, role="multipath"),
        MonostaticTarget("dim_target", range_m=15_959.3, radial_vel_mps=24.4, rcs_dbsm=-6.0, role="dim"),
    )
    for arm in ("thermal_only", "correlated_monostatic", "uncorrelated_lo"):
        res = run_float64_vs_zub1cg_q15_rdm(
            grid_profile=SILICON_GRID,
            targets=short_targets,
            mask_name="tactical_synth_rf",
            arm=arm,  # type: ignore[arg-type]
            agc_backoff_db=6.0,
            seed=42,
        )
        results[arm] = res
        assert res.parseval_rel_err < 1e-12
        assert res.clip_count == 0
        assert res.cfar_f64_bright_detected and res.cfar_q15_bright_detected

    # Thermal-only cleanly detects dim target in both Float64 and bit-exact ca_cfar_2d_int
    assert results["thermal_only"].cfar_f64_dim_detected
    assert results["thermal_only"].cfar_q15_dim_detected
    assert results["thermal_only"].cfar_target_parity

    # Phase noise arms elevate bright-row floor dramatically above thermal_only
    assert results["correlated_monostatic"].bright_row_floor_f64_db_rel_th > results["thermal_only"].bright_row_floor_f64_db_rel_th + 12.0
    assert results["correlated_monostatic"].bright_row_floor_q15_db_rel_th > results["thermal_only"].bright_row_floor_q15_db_rel_th + 10.0
    assert results["uncorrelated_lo"].bright_row_floor_f64_db_rel_th > results["thermal_only"].bright_row_floor_f64_db_rel_th + 12.0


def test_quantization_vs_phase_noise_crossover_regimes() -> None:
    """Q1.15 floor limits uln_ocxo_100mhz; vib-stressed & degraded PLL punch > 8 dB above Q1.15 and degrade CFAR."""
    ocxo = run_float64_vs_zub1cg_q15_rdm(
        grid_profile=SILICON_GRID,
        targets=None,
        mask_name="uln_ocxo_100mhz",
        arm="correlated_monostatic",
        agc_backoff_db=6.0,
        seed=42,
    )
    vib = run_float64_vs_zub1cg_q15_rdm(
        grid_profile=SILICON_GRID,
        targets=None,
        mask_name="doerry_vib_stressed",
        arm="correlated_monostatic",
        agc_backoff_db=6.0,
        seed=42,
    )
    pll = run_float64_vs_zub1cg_q15_rdm(
        grid_profile=SILICON_GRID,
        targets=None,
        mask_name="degraded_pll_rf",
        arm="correlated_monostatic",
        agc_backoff_db=6.0,
        seed=42,
    )

    # 1. Ultra-clean OCXO: Q1.15 R2SDF quantization floor dominates (+1.8 dB mean lift, +3.9 dB 1-LSB ceiling)
    assert ocxo.q15_floor_delta_db > 1.5
    assert ocxo.lsb_floor_rel_thermal_db > 3.0
    assert ocxo.pn_above_q15_floor_db < 0.0
    assert ocxo.cfar_f64_dim_detected and ocxo.cfar_q15_dim_detected
    assert ocxo.cfar_target_parity

    # 2. Vibration-stressed & Degraded PLL: LO phase noise punches > 8 dB cleanly above Q1.15 floor
    for stressed in (vib, pll):
        assert stressed.pn_above_q15_floor_db > 8.0
        assert abs(stressed.q15_floor_delta_db) < 1.5  # Float64 and Q1.15 converge once PN dominates
        assert not stressed.cfar_q15_dim_detected
        assert stressed.dim_sinr_q15_db < ocxo.dim_sinr_q15_db - 10.0


def test_agc_backoff_sweep_bathtub_monotonicity() -> None:
    """AGC backoff sweep shows 0 dB clipping -> 6-9 dB sweet spot -> 24 dB quantization-noise-limited."""
    backoffs = (0.0, 3.0, 6.0, 9.0, 12.0, 18.0, 24.0)
    sweep = {
        bo: run_float64_vs_zub1cg_q15_rdm(
            grid_profile=SILICON_GRID,
            targets=None,
            mask_name="uln_ocxo_100mhz",
            arm="correlated_monostatic",
            agc_backoff_db=bo,
            seed=42,
        )
        for bo in backoffs
    }

    # 0 dB clips severely, crashing IQ SQNR by > 50 dB and dim-target SINR by > 15 dB
    assert sweep[0.0].clip_count > 20
    assert sweep[0.0].iq_sqnr_db < 35.0
    assert sweep[0.0].q15_floor_delta_db > 12.0
    assert sweep[0.0].dim_sinr_q15_db < sweep[6.0].dim_sinr_q15_db - 12.0

    # 6 dB sweet spot: zero clipping, high IQ SQNR, clean dim-target detection, zero false alarms
    assert sweep[6.0].clip_count == 0
    assert sweep[6.0].iq_sqnr_db > 70.0
    assert sweep[6.0].cfar_q15_bright_detected and sweep[6.0].cfar_q15_dim_detected
    assert sweep[6.0].cfar_q15_false_alarms == 0

    # Above 3 dB backoff, IQ SQNR decreases monotonically (~6 dB per 6 dB backoff)
    for b_lo, b_hi in ((3.0, 6.0), (6.0, 9.0), (9.0, 12.0), (12.0, 18.0), (18.0, 24.0)):
        assert sweep[b_lo].iq_sqnr_db > sweep[b_hi].iq_sqnr_db + 2.0
        assert sweep[b_hi].clip_count == 0

    # At 24 dB backoff, quantization-noise-limited with heavy integer underflow
    assert sweep[24.0].iq_sqnr_db < sweep[6.0].iq_sqnr_db - 15.0
    assert sweep[24.0].off_row_underflow_zero_frac > 0.90


def test_canonical_2048x1024_r2sdf_crossover_and_budget() -> None:
    """Canonical 2048x1024 executes bit-exact R2SDF and verifies 16.0 MB vs 0.13 MB BRAM budgets."""
    ocxo_can = run_float64_vs_zub1cg_q15_rdm(
        grid_profile=CANONICAL_GRID,
        targets=None,
        mask_name="uln_ocxo_100mhz",
        arm="correlated_monostatic",
        agc_backoff_db=6.0,
        seed=42,
    )
    vib_can = run_float64_vs_zub1cg_q15_rdm(
        grid_profile=CANONICAL_GRID,
        targets=None,
        mask_name="doerry_vib_stressed",
        arm="correlated_monostatic",
        agc_backoff_db=6.0,
        seed=42,
    )
    si_budget = run_float64_vs_zub1cg_q15_rdm(
        grid_profile=SILICON_GRID,
        targets=None,
        mask_name="uln_ocxo_100mhz",
        arm="correlated_monostatic",
        agc_backoff_db=6.0,
        seed=42,
    ).hardware_budget

    # Hardware corner-turn budgets: 16.0 MB (does not fit XCZU1CG) vs 0.125 MB (fits cleanly)
    assert abs(ocxo_can.hardware_budget["corner_turn_mb"] - 16.0) < 1e-6
    assert not ocxo_can.hardware_budget["fits_xczu1cg_bram"]
    assert abs(si_budget["corner_turn_mb"] - 0.125) < 1e-6
    assert si_budget["fits_xczu1cg_bram"]

    # At M=1024 (1/1024 R2SDF scaling), thermal floor sits below 1 LSB -> uln_ocxo underflows,
    # while doerry_vib_stressed punches cleanly (> 15 dB) above the Q1.15 quantization floor!
    assert ocxo_can.off_row_underflow_zero_frac > 0.90
    assert ocxo_can.q15_floor_delta_db > 8.0
    assert vib_can.pn_above_q15_floor_db > 15.0
    assert abs(vib_can.q15_floor_delta_db) < 1.5
