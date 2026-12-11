"""Monte Carlo & analytical verification for RF/ADC clutter artifact budget & inverter.

Verifies `evaluate_rf_artifact_budget` and `invert_rf_hardware_requirements` in
`model/realistic_clutter.py` against full time-domain I/Q Monte Carlo CPI synthesis
across corner cases:
  1. LO phase-noise haze floor parity (<= 1.0 dB) for L(10 kHz) in {-110, -92, -80} dBc/Hz.
  2. STALO clock-filter f_BW in {5, 20, 200} kHz PRF-zone folding parity (<= 1.0 dB).
  3. Common-path STALO vs non-common TX-unique branch at R = 2.0 km vs 4.5 km (<= 1.0 dB).
  4. Close-in DC skirt (1/f^3 flicker + Doerry Sec. 2.10 vibration + shock-mount) parity (<= 1.5 dB).
  5. Symmetric modulation copies: 0-bin PRF-aliasing across 20/30/40 kHz PRF and <= 0.3 dB
     Bessel J_1(beta)/J_0(beta) spur-level parity (both HPA non-common & STALO common paths).
  6. STC vs AGC + Q1.15 ADC hard-clipping binary-gate splatter parity (<= 1.0 dB) and
     far-range sensitivity preservation under STC vs Fixed AGC.
  7. Requirements-inversion closure: applying inverted specs makes all 5 requirements PASS.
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

from model.realistic_clutter import (  # noqa: E402
    RfHardwareBudgetParams,
    evaluate_rf_artifact_budget,
    invert_rf_hardware_requirements,
    simulate_rf_budget_mc,
)


@pytest.mark.parametrize("pn_10k", [-110.0, -92.0, -80.0])
def test_lo_phase_noise_haze_parity_vs_monte_carlo(pn_10k: float) -> None:
    """Analytical folded LO haze floor matches time-domain Monte Carlo within <= 1.0 dB."""
    params = RfHardwareBudgetParams(
        m_pulses=64,
        prf_hz=30_000.0,
        tau_tx_us=10.0,
        range_km=2.0,
        peak_cnr_db=78.0,
        doppler_window="blackman_harris",
        lo_pn_10khz_dbc_hz=pn_10k,
        lo_stalo_filter_bw_hz=20_000.0,
        psu_ripple_mv_pp=0.0,
        stc_mode="auto_stc",
        adc_sfdr_dbc=120.0,
    )
    ana = evaluate_rf_artifact_budget(params)
    mc = simulate_rf_budget_mc(params, n_mc=180, seed=101)

    dop = np.asarray(ana["dop_hz"])
    far = np.abs(dop) >= 6_000.0
    ana_floor = float(np.median(np.asarray(ana["total_db"])[far]))
    mc_floor = float(np.median(mc["mean_pow_db"][far]))
    # Account for small STC NF shift in ana when comparing against ideal unit-noise MC
    ana_no_stc_nf = float(
        np.median(
            10.0
            * np.log10(
                1.0 + 10.0 ** (np.asarray(ana["lo_haze_db"])[far] / 10.0)
            )
        )
    )
    assert abs(ana_no_stc_nf - mc_floor) <= 1.0, (
        f"pn={pn_10k}: ana={ana_no_stc_nf:.2f} dB vs mc={mc_floor:.2f} dB (ana_tot={ana_floor:.2f})"
    )


@pytest.mark.parametrize("stalo_bw_hz", [5_000.0, 20_000.0, 200_000.0])
def test_stalo_filter_bw_folding_parity(stalo_bw_hz: float) -> None:
    """STALO filter BW controls PRF-zone folding and matches Monte Carlo within <= 1.0 dB."""
    params = RfHardwareBudgetParams(
        m_pulses=64,
        prf_hz=15_000.0,
        tau_tx_us=5.0,  # Low duty cycle (7.5%) -> strong multi-zone folding when H_c is wide
        range_km=2.5,
        peak_cnr_db=76.0,
        doppler_window="blackman_harris",
        lo_pn_10khz_dbc_hz=-90.0,
        lo_stalo_filter_bw_hz=stalo_bw_hz,
        psu_ripple_mv_pp=0.0,
        stc_mode="off",
        adc_noise_rms_lsb=5.0,
        adc_sfdr_dbc=120.0,
    )
    ana = evaluate_rf_artifact_budget(params)
    mc = simulate_rf_budget_mc(params, n_mc=160, seed=202)
    dop = np.asarray(ana["dop_hz"])
    far = np.abs(dop) >= 4_000.0
    ana_floor = float(np.median(10.0 * np.log10(1.0 + 10.0 ** (np.asarray(ana["lo_haze_db"])[far] / 10.0))))
    mc_floor = float(np.median(mc["mean_pow_db"][far]))
    assert abs(ana_floor - mc_floor) <= 1.0, f"bw={stalo_bw_hz}: ana={ana_floor:.2f} vs mc={mc_floor:.2f}"


@pytest.mark.parametrize("range_km", [2.0, 4.5])
@pytest.mark.parametrize("tx_nc_dbc", [-200.0, -90.0])
def test_common_vs_noncommon_path_range_scaling(range_km: float, tx_nc_dbc: float) -> None:
    """Common-path STALO cancels at short range via 4*sin^2; TX-unique path does not."""
    params = RfHardwareBudgetParams(
        m_pulses=64,
        prf_hz=30_000.0,
        tau_tx_us=10.0,
        range_km=range_km,
        peak_cnr_db=78.0,
        doppler_window="blackman_harris",
        lo_pn_10khz_dbc_hz=-92.0,
        lo_stalo_filter_bw_hz=20_000.0,
        lo_pn_tx_unique_10khz_dbc_hz=tx_nc_dbc,
        psu_ripple_mv_pp=0.0,
        stc_mode="off",
        adc_noise_rms_lsb=5.0,
        adc_sfdr_dbc=120.0,
    )
    ana = evaluate_rf_artifact_budget(params)
    mc = simulate_rf_budget_mc(params, n_mc=160, seed=303)
    dop = np.asarray(ana["dop_hz"])
    far = np.abs(dop) >= 6_000.0
    ana_floor = float(np.median(10.0 * np.log10(1.0 + 10.0 ** (np.asarray(ana["lo_haze_db"])[far] / 10.0))))
    mc_floor = float(np.median(mc["mean_pow_db"][far]))
    assert abs(ana_floor - mc_floor) <= 1.0, (
        f"R={range_km}, nc={tx_nc_dbc}: ana={ana_floor:.2f} vs mc={mc_floor:.2f}"
    )


def test_close_in_dc_skirt_flicker_and_vibration_parity() -> None:
    """Close-in 1/f^3 flicker + Doerry Sec. 2.10 vibration skirt matches Monte Carlo <= 1.5 dB."""
    params = RfHardwareBudgetParams(
        m_pulses=128,
        prf_hz=30_000.0,
        tau_tx_us=10.0,
        range_km=3.5,
        peak_cnr_db=82.0,
        doppler_window="blackman_harris",
        lo_pn_10khz_dbc_hz=-92.0,
        lo_pn_corner_hz=2_500.0,
        lo_stalo_filter_bw_hz=20_000.0,
        lo_vib_g_rms=2.0,
        lo_g_sens_ppb_per_g=0.91,
        lo_vib_isolator_fn_hz=0.0,  # Rigid mount -> strong 150-600 Hz vibration skirt
        psu_ripple_mv_pp=0.0,
        stc_mode="off",
        adc_noise_rms_lsb=5.0,
        adc_sfdr_dbc=120.0,
    )
    ana = evaluate_rf_artifact_budget(params)
    mc = simulate_rf_budget_mc(params, n_mc=200, seed=404)
    dop = np.asarray(ana["dop_hz"])
    # Skirt band: 400 Hz .. 2500 Hz (outside BH4 mainlobe, inside vibration + 1/f^3 skirt)
    skirt_band = (np.abs(dop) >= 500.0) & (np.abs(dop) <= 2_500.0)
    ana_skirt_lin = (
        1.0
        + 10.0 ** (np.asarray(ana["window_db"])[skirt_band] / 10.0)
        + 10.0 ** (np.asarray(ana["lo_haze_db"])[skirt_band] / 10.0)
        + 10.0 ** (np.asarray(ana["dc_skirt_db"])[skirt_band] / 10.0)
    )
    ana_skirt_db = 10.0 * np.log10(ana_skirt_lin)
    mc_skirt_db = mc["mean_pow_db"][skirt_band]
    err_db = float(np.median(np.abs(ana_skirt_db - mc_skirt_db)))
    assert err_db <= 1.5, f"Skirt median abs error {err_db:.2f} dB > 1.5 dB"

    # Adding a 35 Hz shock mount isolator must measurably drop the vibration skirt
    params_iso = RfHardwareBudgetParams(**{**params.__dict__, "lo_vib_isolator_fn_hz": 35.0})
    ana_iso = evaluate_rf_artifact_budget(params_iso)
    rigid_mean = float(np.mean(np.asarray(ana["dc_skirt_db"])[skirt_band]))
    iso_mean = float(np.mean(np.asarray(ana_iso["dc_skirt_db"])[skirt_band]))
    assert rigid_mean - iso_mean >= 10.0, f"Expected >=10 dB isolator relief, got {rigid_mean - iso_mean:.1f} dB"


@pytest.mark.parametrize("prf_hz", [20_000.0, 30_000.0, 40_000.0])
@pytest.mark.parametrize("mod_path", ["hpa_noncommon", "stalo_common"])
def test_symmetric_modulation_spurs_0bin_and_bessel_parity(prf_hz: float, mod_path: str) -> None:
    """PRF-aliased spur bin matches MC to 0 bins and Bessel J1/J0 level matches <= 0.3 dB."""
    params = RfHardwareBudgetParams(
        m_pulses=128,
        prf_hz=prf_hz,
        tau_tx_us=10.0,
        range_km=2.0,
        peak_cnr_db=80.0,
        doppler_window="blackman_harris",
        lo_pn_10khz_dbc_hz=-130.0,  # Quiet LO to isolate spurs cleanly
        mod_freq_hz=62_800.0,
        psu_ripple_mv_pp=60.0,
        psu_psrr_db=6.0,
        hpa_phase_push_deg_per_v=58.0,
        mod_2nd_harmonic_ratio_db=-40.0,
        mod_path=mod_path,
        stc_mode="off",
        adc_noise_rms_lsb=5.0,
        adc_sfdr_dbc=120.0,
    )
    ana = evaluate_rf_artifact_budget(params)
    mc = simulate_rf_budget_mc(params, n_mc=20, seed=505)

    dop = np.asarray(ana["dop_hz"])
    f_alias = ana["kpis"]["spur1_alias_hz"]
    # Expected positive & negative spur bins
    pos_idx_pred = int(np.argmin(np.abs(dop - f_alias)))
    neg_idx_pred = int(np.argmin(np.abs(dop + f_alias)))

    # Locate actual peaks in positive & negative half-planes outside DC mainlobe (> 1 kHz)
    pos_mask = dop > 1_000.0
    neg_mask = dop < -1_000.0
    pos_indices = np.where(pos_mask)[0]
    neg_indices = np.where(neg_mask)[0]
    pos_idx_mc = int(pos_indices[int(np.argmax(mc["mean_pow_db"][pos_mask]))])
    neg_idx_mc = int(neg_indices[int(np.argmax(mc["mean_pow_db"][neg_mask]))])

    assert pos_idx_mc == pos_idx_pred, f"PRF={prf_hz}: pos bin MC {pos_idx_mc} != pred {pos_idx_pred}"
    assert neg_idx_mc == neg_idx_pred, f"PRF={prf_hz}: neg bin MC {neg_idx_mc} != pred {neg_idx_pred}"

    # Spur-to-carrier parity <= 0.3 dB (comparing analytical spur curve peak vs MC peak at exact bin)
    ana_pos_db = ana["mod_spurs_db"][pos_idx_pred]
    mc_pos_db = float(mc["mean_pow_db"][pos_idx_pred])
    mc_neg_db = float(mc["mean_pow_db"][neg_idx_pred])
    assert abs(ana_pos_db - mc_pos_db) <= 0.3, f"pos spur err: ana={ana_pos_db:.2f} vs mc={mc_pos_db:.2f}"
    assert abs(ana_pos_db - mc_neg_db) <= 0.3, f"neg spur err: ana={ana_pos_db:.2f} vs mc={mc_neg_db:.2f}"


def test_stc_vs_agc_and_adc_clipping_splatter_parity() -> None:
    """Q1.15 hard-clipping cross-range splatter matches binary-gate Bussgang model <= 1.0 dB."""
    params_clip = RfHardwareBudgetParams(
        m_pulses=64,
        n_range=256,
        prf_hz=30_000.0,
        range_km=2.0,
        peak_cnr_db=84.0,
        doppler_window="blackman_harris",
        lo_pn_10khz_dbc_hz=-86.0,
        lo_stalo_filter_bw_hz=20_000.0,
        psu_ripple_mv_pp=0.0,
        adc_bits=16,
        adc_noise_rms_lsb=200.0,
        adc_sfdr_dbc=120.0,
        stc_mode="off",
        clutter_wall_bins_eff=12.0,
    )
    ana = evaluate_rf_artifact_budget(params_clip)
    mc = simulate_rf_budget_mc(params_clip, n_mc=25, seed=606, include_adc_clip=True)

    # Target-referred clean-bin floor in MC is clean_bin_mean_pow_lin / alpha^2
    alpha = ana["kpis"]["bussgang_alpha"]
    assert alpha < 0.4, f"Expected heavy clipping (alpha < 0.4), got {alpha}"
    assert ana["kpis"]["adc_clip_pct"] > 75.0
    mc_clean_target_ref_db = 10.0 * math.log10(mc["clean_bin_mean_pow_lin"] / (alpha ** 2))
    # Analytical clean-bin target-referred floor over far Doppler bins = thermal_eff + clip_splatter
    dop = np.asarray(ana["dop_hz"])
    far = np.abs(dop) >= 6_000.0
    ana_clean_lin = float(
        np.mean(
            10.0 ** (np.asarray(ana["thermal_db"])[far] / 10.0)
            + 10.0 ** (np.asarray(ana["adc_clip_sfdr_db"])[far] / 10.0)
        )
    )
    ana_clean_db = 10.0 * math.log10(ana_clean_lin)
    assert abs(ana_clean_db - mc_clean_target_ref_db) <= 1.0, (
        f"Clipped clean-bin floor: ana={ana_clean_db:.2f} dB vs MC={mc_clean_target_ref_db:.2f} dB"
    )

    # Compare Auto-STC vs Fixed AGC: both prevent clipping, but Fixed AGC penalizes far range!
    p_stc = RfHardwareBudgetParams(**{**params_clip.__dict__, "stc_mode": "auto_stc"})
    ev_stc = evaluate_rf_artifact_budget(p_stc)
    assert ev_stc["kpis"]["adc_clip_pct"] < 0.5
    assert ev_stc["kpis"]["far_range_agc_penalty_db"] == 0.0

    p_agc = RfHardwareBudgetParams(
        **{**params_clip.__dict__, "stc_mode": "fixed_agc", "stc_atten_db": ev_stc["kpis"]["stc_atten_applied_db"]}
    )
    ev_agc = evaluate_rf_artifact_budget(p_agc)
    assert ev_agc["kpis"]["far_range_agc_penalty_db"] > 0.0


def test_requirements_inversion_achieves_all_pass() -> None:
    """Inverting requirements on a failing baseline yields a spec set where all 5 checks PASS."""
    p_fail = RfHardwareBudgetParams(
        peak_cnr_db=80.0,
        doppler_window="blackman_harris",
        lo_pn_10khz_dbc_hz=-86.0,
        psu_ripple_mv_pp=80.0,
        stc_mode="off",
        adc_sfdr_dbc=40.0,
    )
    inv = invert_rf_hardware_requirements(p_fail)
    assert not inv["all_passed"]
    # Also verify Taylor window fails the SLL check at 80 dB CNR
    inv_taylor = invert_rf_hardware_requirements(
        RfHardwareBudgetParams(**{**p_fail.__dict__, "doppler_window": "taylor"})
    )
    sll_row = next(r for r in inv_taylor["rows"] if "Window SLL" in r["parameter"])
    assert not sll_row["passed"]

    # Apply every inverted requirement (with tiny 0.2 dB rounding margin)
    p_pass = RfHardwareBudgetParams(
        peak_cnr_db=80.0,
        doppler_window="blackman_harris",
        lo_pn_10khz_dbc_hz=inv["req_lo_10khz_dbc_hz"] - 0.2,
        psu_ripple_mv_pp=max(0.01, inv["req_vpp_mv"] * 0.95),
        stc_mode="manual",
        stc_atten_db=inv["req_stc_atten_db"] + 0.2,
        adc_sfdr_dbc=inv["req_adc_sfdr_dbc"] + 0.5,
    )
    inv_after = invert_rf_hardware_requirements(p_pass)
    assert inv_after["all_passed"], f"Expected all_passed=True, got rows={inv_after['rows']}"


def test_embedded_js_matches_python_budget_within_0p05_db() -> None:
    """Embedded JS RF budget engine in tower_clutter_hil_study.html matches Python < 0.05 dB."""
    import json
    import re
    import shutil
    import subprocess

    html_path = REPO_ROOT / "studies" / "tower_clutter_hil_study.html"
    if not html_path.exists() or shutil.which("node") is None:
        pytest.skip("HTML report or node runtime unavailable")

    raw = html_path.read_text(encoding="utf-8")
    m = re.search(r"// === RF_BUDGET_ENGINE_START ===(.*?)// === RF_BUDGET_ENGINE_END ===", raw, re.S)
    assert m, "Could not locate RF_BUDGET_ENGINE markers in tower_clutter_hil_study.html"
    js_engine = m.group(1)

    scenarios = [
        RfHardwareBudgetParams(),  # Torrance 8 deg default
        RfHardwareBudgetParams(
            peak_cnr_db=88.0, stc_mode="off", wind_mps=4.5, doppler_window="taylor"
        ),  # Heavy clip + Taylor + ICM
        RfHardwareBudgetParams(
            peak_cnr_db=80.0, range_km=6.0, lo_vib_g_rms=2.2, lo_vib_isolator_fn_hz=40.0, stc_mode="auto_stc"
        ),  # Airborne vib + isolator + Auto-STC
        RfHardwareBudgetParams(
            peak_cnr_db=76.0,
            lo_pn_10khz_dbc_hz=-112.0,
            lo_pn_tx_unique_10khz_dbc_hz=-92.0,
            mod_path="stalo_common",
            prf_hz=20_000.0,
            doppler_window="hann",
        ),  # Non-common TX + common STALO spur + Hann
        RfHardwareBudgetParams(
            peak_cnr_db=86.0, stc_mode="fixed_agc", stc_atten_db=30.0, adc_bits=12, adc_sfdr_dbc=68.0
        ),  # Fixed AGC + 12-bit SFDR
    ]

    payload = [s.__dict__ for s in scenarios]
    driver = (
        js_engine
        + "\nconst cases = "
        + json.dumps(payload)
        + ";\nconst out = cases.map(p => { const ev = evalRfArtifactBudgetJS(p); return { ev, inv: invertRfHardwareReqsJS(p, ev) }; });\n"
        + "process.stdout.write(JSON.stringify(out));\n"
    )
    proc = subprocess.run(["node", "-e", driver], capture_output=True, text=True, check=True)
    js_results = json.loads(proc.stdout)

    for idx, (sc, js_res) in enumerate(zip(scenarios, js_results)):
        py_ev = evaluate_rf_artifact_budget(sc)
        py_inv = invert_rf_hardware_requirements(sc)
        js_ev = js_res["ev"]
        js_inv = js_res["inv"]

        for key in ("total_db", "thermal_db", "window_db", "lo_haze_db", "dc_skirt_db", "mod_spurs_db", "adc_clip_sfdr_db"):
            diff = np.max(np.abs(np.asarray(py_ev[key]) - np.asarray(js_ev[key])))
            assert diff < 0.05, f"Scenario {idx} curve {key} max diff {diff:.4f} dB >= 0.05 dB"

        for rkey in ("req_lo_10khz_dbc_hz", "req_spur_dbc", "req_vpp_mv", "req_stc_atten_db", "req_adc_sfdr_dbc"):
            err = abs(float(py_inv[rkey]) - float(js_inv[rkey]))
            tol = 0.05 if rkey != "req_vpp_mv" else max(0.05, 0.005 * abs(float(py_inv[rkey])))
            assert err < tol, f"Scenario {idx} inv {rkey}: py={py_inv[rkey]} vs js={js_inv[rkey]}"

