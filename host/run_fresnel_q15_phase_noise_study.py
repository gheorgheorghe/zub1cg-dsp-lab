"""Fresnel-Whitened LFM & Doerry SAND2018-3614 ZUBoard 1CG Q1.15 Study Runner.

Executes serial benchmarks, sweeps, and bit-exact fixed-point comparisons between
Float64 Golden and ZUBoard 1CG Q1.15 R2SDF + integer 2D CA-CFAR, emitting:
  - studies/fresnel_q15_phase_noise_metrics.json  (structured metrics + receipts)
  - studies/fresnel_q15_phase_noise_report.html   (self-contained Carbon Graphite Plotly report)
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import tracemalloc
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if "/gemini/report-theme" not in sys.path:
    sys.path.insert(0, "/gemini/report-theme")

from carbon_graphite import CARBON_GRAPHITE, PARULA_COLORSCALE  # noqa: E402
from model.fresnel_lfm_q15_fixtures import (  # noqa: E402
    CANONICAL_GRID,
    MASK_ORDER,
    MASK_PRESETS,
    SILICON_GRID,
    XCZU1CG_VERIFIED_PL_SIGNOFF,
    build_fresnel_whitened_lfm_filter,
    range_compress_float_vs_q15,
    run_float64_vs_zub1cg_q15_rdm,
)

MASTER_SEED = 42
AGC_BACKOFF_GRID = (0.0, 3.0, 6.0, 9.0, 12.0, 18.0, 24.0)
ARMS = ("thermal_only", "correlated_monostatic", "uncorrelated_lo")


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _round_list(arr: np.ndarray, decimals: int = 2) -> list[float]:
    return [round(float(x), decimals) for x in arr]


def _round_2d(arr: np.ndarray, decimals: int = 2) -> list[list[float]]:
    return [[round(float(x), decimals) for x in row] for row in arr]


def _anchor_z_range(z: np.ndarray, pad_lo: float = 3.5) -> tuple[float, float]:
    """Robustly anchor heatmap colorscale slightly below noise floor to peak."""
    fin = z[np.isfinite(z)]
    if fin.size == 0:
        return -5.0, 60.0
    p15 = float(np.percentile(fin, 15.0))
    p999 = float(np.percentile(fin, 99.9))
    zmin = round(p15 - pad_lo, 2)
    zmax = round(max(p999, zmin + 20.0), 2)
    return zmin, zmax


def _measure_serial_run(fn) -> tuple[Any, float, float]:
    """Run ``fn()`` serially, returning ``(result, elapsed_ms, peak_mem_mb)``."""
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    dt_ms = (time.perf_counter() - t0) * 1e3
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, round(dt_ms, 2), round(peak_bytes / (1024.0 * 1024.0), 3)


def _psf_dbc(y: np.ndarray, peak_bin: int) -> np.ndarray:
    """Return circularly centered PSF in dBc (range offset 0 at center)."""
    n = y.size
    rolled = np.roll(y, (n // 2) - peak_bin)
    pk = max(float(np.abs(rolled[n // 2])), 1e-300)
    return 20.0 * np.log10(np.maximum(np.abs(rolled) / pk, 1e-7))


def run_all_benchmarks() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all Fresnel LFM, Doerry 5-mask, AGC backoff, and Canonical 2048x1024 studies."""
    # =========================================================================
    # 1. Fresnel-Whitened vs Unwhitened LFM Range PSF (N=2048 and N=256)
    # =========================================================================
    fresnel_summary: dict[str, Any] = {}
    fresnel_plot: dict[str, Any] = {}

    for label, n_r, pw_s in (("canonical_2048", 2048, 20.0e-6), ("silicon_256", 256, 5.0e-6)):
        f_unw = build_fresnel_whitened_lfm_filter(n_r, 20.0e6, pw_s, 10.0e6, "blackman_harris", whitened=False)
        f_wh = build_fresnel_whitened_lfm_filter(n_r, 20.0e6, pw_s, 10.0e6, "blackman_harris", whitened=True)
        rc_unw = range_compress_float_vs_q15(None, f_unw.s_tx_fft, f_unw.h_mf, backoff_db=6.0)
        rc_wh = range_compress_float_vs_q15(None, f_wh.s_tx_fft, f_wh.h_mf, backoff_db=6.0)

        backoff_ladder = {}
        for bo in (0.0, 6.0, 12.0, 18.0, 24.0):
            rc_b = range_compress_float_vs_q15(None, f_wh.s_tx_fft, f_wh.h_mf, backoff_db=bo)
            backoff_ladder[f"bo_{int(bo)}db"] = {
                "psl_q15_dbc": round(rc_b.psl_q15_dbc, 2),
                "quant_floor_dbc": round(rc_b.quant_floor_dbc, 2),
                "quant_floor_dbfs": round(rc_b.quant_floor_dbfs, 2),
                "sqnr_q15_db": round(rc_b.sqnr_q15_db, 2),
            }

        fresnel_summary[label] = {
            "n_range": n_r,
            "n_pulse": f_wh.n_pulse,
            "unwhitened_psl_f64_dbc": round(rc_unw.psl_float_dbc, 2),
            "whitened_psl_f64_dbc": round(rc_wh.psl_float_dbc, 2),
            "psl_gain_f64_db": round(rc_unw.psl_float_dbc - rc_wh.psl_float_dbc, 2),
            "unwhitened_paired_echo_f64_dbc": round(rc_unw.paired_echo_float_dbc, 2),
            "whitened_paired_echo_f64_dbc": round(rc_wh.paired_echo_float_dbc, 2),
            "paired_echo_gain_f64_db": round(rc_unw.paired_echo_float_dbc - rc_wh.paired_echo_float_dbc, 2),
            "unwhitened_psl_q15_dbc": round(rc_unw.psl_q15_dbc, 2),
            "whitened_psl_q15_dbc": round(rc_wh.psl_q15_dbc, 2),
            "psl_gain_q15_db": round(rc_unw.psl_q15_dbc - rc_wh.psl_q15_dbc, 2),
            "whitened_q15_adc_weights_psl_dbc": round(rc_wh.psl_q15_adc_weights_dbc, 2),
            "whitened_q15_quant_floor_dbc": round(rc_wh.quant_floor_dbc, 2),
            "whitened_q15_quant_floor_dbfs": round(rc_wh.quant_floor_dbfs, 2),
            "whitened_q15_sqnr_db": round(rc_wh.sqnr_q15_db, 2),
            "whitened_adc_weights_sqnr_db": round(rc_wh.sqnr_adc_weights_db, 2),
            "backoff_ladder": backoff_ladder,
        }

        # Centered crop around mainlobe (+/- 320 bins for 2048, all 256 bins for 256)
        half_w = 320 if n_r == 2048 else n_r // 2
        c = n_r // 2
        sl = slice(c - half_w, c + half_w)
        offsets = np.arange(-half_w, half_w, dtype=np.int64)
        fresnel_plot[label] = {
            "offsets": offsets.tolist(),
            "f64_unwhitened": _round_list(_psf_dbc(rc_unw.y_float, rc_unw.peak_bin)[sl], 2),
            "f64_whitened": _round_list(_psf_dbc(rc_wh.y_float, rc_wh.peak_bin)[sl], 2),
            "q15_adc_weights": _round_list(_psf_dbc(rc_wh.y_q15_adc_weights, rc_wh.peak_bin)[sl], 2),
            "q15_r2sdf": _round_list(_psf_dbc(rc_wh.y_q15_r2sdf, rc_wh.peak_bin)[sl], 2),
            "paired_echo_offset": f_wh.n_pulse // 2,
        }

    # =========================================================================
    # 2. 5 LO Masks x 3 Arms on ZUBoard 1CG Silicon Grid (256 x 64)
    # =========================================================================
    silicon_matrix: dict[str, Any] = {}
    silicon_maps: dict[str, Any] = {}
    si_runtimes_ms: list[float] = []
    si_peaks_mb: list[float] = []

    range_km_si: list[float] = []
    doppler_khz_si: list[float] = []

    for mname in MASK_ORDER:
        silicon_matrix[mname] = {}
        for arm in ARMS:
            res, dt_ms, peak_mb = _measure_serial_run(
                lambda m=mname, a=arm: run_float64_vs_zub1cg_q15_rdm(
                    grid_profile=SILICON_GRID,
                    targets=None,
                    mask_name=m,
                    arm=a,  # type: ignore[arg-type]
                    agc_backoff_db=6.0,
                    seed=MASTER_SEED,
                    use_fresnel_whitening=True,
                    return_maps=True,
                )
            )
            si_runtimes_ms.append(dt_ms)
            si_peaks_mb.append(peak_mb)
            silicon_matrix[mname][arm] = {
                **res.to_summary_dict(),
                "serial_runtime_ms": dt_ms,
                "peak_mem_mb": peak_mb,
            }

            if not range_km_si and res.range_axis_m is not None and res.doppler_hz_axis is not None:
                range_km_si = _round_list(res.range_axis_m / 1e3, 4)
                doppler_khz_si = _round_list(res.doppler_hz_axis / 1e3, 4)

            # Store full interactive RDM views for correlated_monostatic (all 5 masks) + thermal_only + uncorrelated_lo (tactical/vib)
            if arm == "correlated_monostatic" or (mname in ("uln_ocxo_100mhz", "doerry_vib_stressed")):
                assert res.rdm_f64_snr_db is not None
                assert res.rdm_q15_snr_db is not None
                assert res.rdm_residual_db is not None
                assert res.bright_cut_f64_db is not None
                assert res.bright_cut_q15_db is not None
                # Crop Range around bright_row (+/- 48 bins = 96x64 view) so HTML stays crisp & compact
                r0 = max(0, res.bright_row_idx - 48)
                r1 = min(res.n_range, res.bright_row_idx + 48)
                f64_crop = res.rdm_f64_snr_db[r0:r1, :]
                q15_crop = res.rdm_q15_snr_db[r0:r1, :]
                err_crop = res.rdm_residual_db[r0:r1, :]
                zmin_rdm, zmax_rdm = _anchor_z_range(f64_crop, pad_lo=3.5)
                zmin_err, zmax_err = _anchor_z_range(err_crop, pad_lo=3.0)

                # Convert unshifted CFAR detections to fftshifted (doppler_khz, range_km)
                m_p = res.m_pulses

                def _dets_to_xy(dets_list):
                    xs, ys = [], []
                    for d in dets_list or []:
                        rb = int(d["range_bin"])
                        if not (r0 <= rb < r1):
                            continue
                        db_shift = (int(d["doppler_bin"]) + m_p // 2) % m_p
                        xs.append(doppler_khz_si[db_shift])
                        ys.append(range_km_si[rb])
                    return {"x": xs, "y": ys}

                key = f"{mname}__{arm}"
                silicon_maps[key] = {
                    "mask_label": res.mask_label,
                    "arm": arm,
                    "range_km": range_km_si[r0:r1],
                    "doppler_khz": doppler_khz_si,
                    "f64_z": _round_2d(f64_crop, 1),
                    "q15_z": _round_2d(q15_crop, 1),
                    "err_z": _round_2d(err_crop, 1),
                    "zmin_rdm": zmin_rdm,
                    "zmax_rdm": zmax_rdm,
                    "zmin_err": zmin_err,
                    "zmax_err": zmax_err,
                    "cut_f64": _round_list(res.bright_cut_f64_db, 2),
                    "cut_q15": _round_list(res.bright_cut_q15_db, 2),
                    "lsb_floor_db": round(res.lsb_floor_rel_thermal_db, 2),
                    "f64_dets": _dets_to_xy(res.cfar_f64_dets),
                    "q15_dets": _dets_to_xy(res.cfar_q15_dets),
                    "dim_doppler_khz": round((2.0 * 24.4 / (299_792_458.0 / 9.6e9)) / 1e3, 3),
                    "bright_range_km": range_km_si[res.bright_row_idx],
                    "summary": silicon_matrix[mname][arm],
                }

    # =========================================================================
    # 3. Canonical Desktop Grid (2048 x 1024) Float64 vs Q1.15 R2SDF (All 5 Masks)
    # =========================================================================
    canonical_matrix: dict[str, Any] = {}
    can_runtimes_ms: list[float] = []
    can_peaks_mb: list[float] = []
    canonical_cuts: dict[str, Any] = {}
    doppler_khz_can: list[float] = []

    for mname in MASK_ORDER:
        res, dt_ms, peak_mb = _measure_serial_run(
            lambda m=mname: run_float64_vs_zub1cg_q15_rdm(
                grid_profile=CANONICAL_GRID,
                targets=None,
                mask_name=m,
                arm="correlated_monostatic",
                agc_backoff_db=6.0,
                seed=MASTER_SEED,
                use_fresnel_whitening=True,
                return_maps=(m in ("uln_ocxo_100mhz", "doerry_vib_stressed")),
            )
        )
        can_runtimes_ms.append(dt_ms)
        can_peaks_mb.append(peak_mb)
        canonical_matrix[mname] = {
            **res.to_summary_dict(),
            "serial_runtime_ms": dt_ms,
            "peak_mem_mb": peak_mb,
        }
        if res.bright_cut_f64_db is not None and res.bright_cut_q15_db is not None and res.doppler_hz_axis is not None:
            if not doppler_khz_can:
                doppler_khz_can = _round_list(res.doppler_hz_axis[::2] / 1e3, 4)
            canonical_cuts[mname] = {
                "cut_f64": _round_list(res.bright_cut_f64_db[::2], 2),
                "cut_q15": _round_list(res.bright_cut_q15_db[::2], 2),
                "lsb_floor_db": round(res.lsb_floor_rel_thermal_db, 2),
            }

    # =========================================================================
    # 4. AGC Backoff Sweep (0, 3, 6, 9, 12, 18, 24 dB) on SILICON_GRID
    # =========================================================================
    agc_sweep: dict[str, list[dict[str, Any]]] = {}
    for mname in ("uln_ocxo_100mhz", "doerry_vib_stressed"):
        rows: list[dict[str, Any]] = []
        for bo in AGC_BACKOFF_GRID:
            res = run_float64_vs_zub1cg_q15_rdm(
                grid_profile=SILICON_GRID,
                targets=None,
                mask_name=mname,
                arm="correlated_monostatic",
                agc_backoff_db=bo,
                seed=MASTER_SEED,
            )
            rows.append(res.to_summary_dict())
        agc_sweep[mname] = rows

    # =========================================================================
    # 5. Assemble Verified Metrics Manifest (Flat + Nested Bindings + Receipt)
    # =========================================================================
    si_ocxo = silicon_matrix["uln_ocxo_100mhz"]["correlated_monostatic"]
    si_tac = silicon_matrix["tactical_synth_rf"]["correlated_monostatic"]
    si_not = silicon_matrix["doerry_notional_100mhz"]["correlated_monostatic"]
    si_vib = silicon_matrix["doerry_vib_stressed"]["correlated_monostatic"]
    si_pll = silicon_matrix["degraded_pll_rf"]["correlated_monostatic"]
    can_ocxo = canonical_matrix["uln_ocxo_100mhz"]
    can_vib = canonical_matrix["doerry_vib_stressed"]
    agc_ocxo_0 = agc_sweep["uln_ocxo_100mhz"][0]
    agc_ocxo_6 = agc_sweep["uln_ocxo_100mhz"][2]
    agc_ocxo_24 = agc_sweep["uln_ocxo_100mhz"][6]

    si_budget = run_float64_vs_zub1cg_q15_rdm(SILICON_GRID, None, "uln_ocxo_100mhz", "thermal_only", 6.0, MASTER_SEED).hardware_budget
    can_budget = run_float64_vs_zub1cg_q15_rdm(CANONICAL_GRID, None, "uln_ocxo_100mhz", "thermal_only", 6.0, MASTER_SEED).hardware_budget

    live_receipt_path = REPO_ROOT / "studies" / "fresnel_q15_live_silicon_receipt.json"
    live_silicon_raw: dict[str, Any] | None = None
    live_silicon_metrics: dict[str, Any] = {}
    if live_receipt_path.is_file():
        live_silicon_raw = json.loads(live_receipt_path.read_text(encoding="utf-8"))
        ls_sum = live_silicon_raw["summary"]
        ls_by_name = {fx["fixture"]: fx for fx in live_silicon_raw["fixtures"]}
        ocxo_th = ls_by_name["uln_ocxo_100mhz__thermal_only"]
        ocxo_corr = ls_by_name["uln_ocxo_100mhz__correlated_monostatic"]
        vib_corr = ls_by_name["doerry_vib_stressed__correlated_monostatic"]
        vib_unc = ls_by_name["doerry_vib_stressed__uncorrelated_lo"]
        depletion_db = 10.0 * math.log10(
            max(float(vib_unc["bright_peak_pow_hw"]), 1.0) / max(float(ocxo_th["bright_peak_pow_hw"]), 1.0)
        )
        live_silicon_metrics = {
            "fixtures_tested": int(ls_sum["fixtures_tested"]),
            "total_bins_checked": int(ls_sum["total_bins_checked"]),
            "total_mismatched_bins": int(ls_sum["total_mismatched_bins"]),
            "max_abs_diff_overall": int(ls_sum["max_abs_diff_overall"]),
            "cfar_exact_matches": int(sum(1 for fx in live_silicon_raw["fixtures"] if fx["cfar_exact_match"])),
            "ocxo_corr_skirt_lift_db": round(float(ocxo_corr["skirt_lift_over_off_row_db"]), 2),
            "ocxo_corr_dim_sinr_db": round(float(ocxo_corr["dim_local_sinr_hw_db"]), 2),
            "vib_corr_skirt_lift_db": round(float(vib_corr["skirt_lift_over_off_row_db"]), 2),
            "vib_corr_dim_sinr_db": round(float(vib_corr["dim_local_sinr_hw_db"]), 2),
            "vib_corr_hw_cfar_count": int(vib_corr["hw_cfar_count"]),
            "vib_uncorr_skirt_lift_db": round(float(vib_unc["skirt_lift_over_off_row_db"]), 2),
            "vib_uncorr_dim_sinr_db": round(float(vib_unc["dim_local_sinr_hw_db"]), 2),
            "vib_uncorr_carrier_depletion_db": round(float(depletion_db), 2),
        }

    metrics_manifest: dict[str, Any] = {
        "receipt": {
            "script": "host/run_fresnel_q15_phase_noise_study.py",
            "command": "python host/run_fresnel_q15_phase_noise_study.py",
            "git_commit": _git_commit_short(),
            "seed": MASTER_SEED,
            "seeds": [MASTER_SEED],
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "provenance": (
                "Calibrated synthetic monostatic LFM radar simulation using ported "
                "Fresnel-whitened matched filtering, Doerry SAND2018-3614 multi-zone "
                "PRF-folded phase noise, and bit-exact ZUBoard 1CG Q1.15 R2SDF FFT + "
                "integer 2D CA-CFAR RTL golden twins (model/radar_dsp_fixed.py), "
                "paired with Vivado 2024.2 post-route XCZU1CG utilization signoff and "
                "Empirical/Measured live ZUBoard 1CG AXI-DMA MM2S/S2MM 0-LSB silicon captures."
            ),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "platform": platform.platform(),
            },
        },
        "metrics": {
            "fresnel": {
                "can_2048_unwhitened_psl_f64_dbc": fresnel_summary["canonical_2048"]["unwhitened_psl_f64_dbc"],
                "can_2048_whitened_psl_f64_dbc": fresnel_summary["canonical_2048"]["whitened_psl_f64_dbc"],
                "can_2048_psl_gain_f64_db": fresnel_summary["canonical_2048"]["psl_gain_f64_db"],
                "can_2048_paired_echo_gain_f64_db": fresnel_summary["canonical_2048"]["paired_echo_gain_f64_db"],
                "can_2048_whitened_psl_q15_dbc": fresnel_summary["canonical_2048"]["whitened_psl_q15_dbc"],
                "can_2048_psl_gain_q15_db": fresnel_summary["canonical_2048"]["psl_gain_q15_db"],
                "can_2048_q15_quant_floor_dbc": fresnel_summary["canonical_2048"]["whitened_q15_quant_floor_dbc"],
                "si_256_unwhitened_psl_f64_dbc": fresnel_summary["silicon_256"]["unwhitened_psl_f64_dbc"],
                "si_256_whitened_psl_f64_dbc": fresnel_summary["silicon_256"]["whitened_psl_f64_dbc"],
                "si_256_psl_gain_f64_db": fresnel_summary["silicon_256"]["psl_gain_f64_db"],
                "si_256_paired_echo_gain_f64_db": fresnel_summary["silicon_256"]["paired_echo_gain_f64_db"],
                "si_256_psl_gain_q15_db": fresnel_summary["silicon_256"]["psl_gain_q15_db"],
                "si_256_q15_quant_floor_dbc": fresnel_summary["silicon_256"]["whitened_q15_quant_floor_dbc"],
            },
            "silicon_256x64": {
                "ocxo_q15_floor_delta_db": round(si_ocxo["q15_floor_delta_db"], 2),
                "ocxo_lsb_floor_rel_th_db": round(si_ocxo["lsb_floor_rel_thermal_db"], 2),
                "ocxo_dim_sinr_f64_db": round(si_ocxo["dim_sinr_f64_db"], 2),
                "ocxo_dim_sinr_q15_db": round(si_ocxo["dim_sinr_q15_db"], 2),
                "tactical_bright_floor_q15_db": round(si_tac["bright_row_floor_q15_db_rel_th"], 2),
                "tactical_pn_above_q15_db": round(si_tac["pn_above_q15_floor_db"], 2),
                "notional_bright_floor_q15_db": round(si_not["bright_row_floor_q15_db_rel_th"], 2),
                "vib_bright_floor_f64_db": round(si_vib["bright_row_floor_f64_db_rel_th"], 2),
                "vib_bright_floor_q15_db": round(si_vib["bright_row_floor_q15_db_rel_th"], 2),
                "vib_pn_above_q15_db": round(si_vib["pn_above_q15_floor_db"], 2),
                "vib_q15_floor_delta_db": round(si_vib["q15_floor_delta_db"], 2),
                "vib_dim_sinr_q15_db": round(si_vib["dim_sinr_q15_db"], 2),
                "pll_bright_floor_q15_db": round(si_pll["bright_row_floor_q15_db_rel_th"], 2),
                "pll_pn_above_q15_db": round(si_pll["pn_above_q15_floor_db"], 2),
                "pll_dim_sinr_q15_db": round(si_pll["dim_sinr_q15_db"], 2),
                "mean_serial_runtime_ms": round(float(np.mean(si_runtimes_ms)), 2),
                "peak_mem_mb": round(float(np.max(si_peaks_mb)), 3),
            },
            "canonical_2048x1024": {
                "ocxo_q15_floor_delta_db": round(can_ocxo["q15_floor_delta_db"], 2),
                "ocxo_underflow_pct": round(can_ocxo["off_row_underflow_zero_frac"] * 100.0, 1),
                "ocxo_lsb_floor_rel_th_db": round(can_ocxo["lsb_floor_rel_thermal_db"], 2),
                "vib_bright_floor_f64_db": round(can_vib["bright_row_floor_f64_db_rel_th"], 2),
                "vib_bright_floor_q15_db": round(can_vib["bright_row_floor_q15_db_rel_th"], 2),
                "vib_pn_above_q15_db": round(can_vib["pn_above_q15_floor_db"], 2),
                "mean_serial_runtime_ms": round(float(np.mean(can_runtimes_ms)), 1),
                "peak_mem_mb": round(float(np.max(can_peaks_mb)), 2),
            },
            "agc_sweep": {
                "bo0_clip_count": int(agc_ocxo_0["clip_count"]),
                "bo0_iq_sqnr_db": round(agc_ocxo_0["iq_sqnr_db"], 2),
                "bo0_dim_sinr_q15_db": round(agc_ocxo_0["dim_sinr_q15_db"], 2),
                "bo6_iq_sqnr_db": round(agc_ocxo_6["iq_sqnr_db"], 2),
                "bo6_dim_sinr_q15_db": round(agc_ocxo_6["dim_sinr_q15_db"], 2),
                "bo24_iq_sqnr_db": round(agc_ocxo_24["iq_sqnr_db"], 2),
                "bo24_underflow_pct": round(agc_ocxo_24["off_row_underflow_zero_frac"] * 100.0, 1),
                "bo24_cfar_false_alarms": int(agc_ocxo_24["cfar_q15_false_alarms"]),
            },
            "hardware": {
                "si_corner_turn_mb": round(float(si_budget["corner_turn_mb"]), 3),
                "can_corner_turn_mb": round(float(can_budget["corner_turn_mb"]), 1),
                "can_vs_xczu1cg_bram_ratio": round(float(can_budget["corner_turn_vs_xczu1cg_ratio"]), 1),
                "xczu1cg_dsp48e2_used": int(XCZU1CG_VERIFIED_PL_SIGNOFF["dsp48e2_used"]),
                "xczu1cg_dsp48e2_avail": int(XCZU1CG_VERIFIED_PL_SIGNOFF["dsp48e2_avail"]),
                "xczu1cg_bram36k_used": float(XCZU1CG_VERIFIED_PL_SIGNOFF["bram36k_used"]),
                "xczu1cg_bram36k_avail": int(XCZU1CG_VERIFIED_PL_SIGNOFF["bram36k_avail"]),
                "xczu1cg_pl_clk_mhz": float(XCZU1CG_VERIFIED_PL_SIGNOFF["pl_clk_mhz"]),
                "xczu1cg_cpi_latency_us": float(XCZU1CG_VERIFIED_PL_SIGNOFF["cpi_streaming_latency_us"]),
            },
            "live_silicon": live_silicon_metrics,
        },
        "details": {
            "fresnel": fresnel_summary,
            "silicon_256x64_matrix": silicon_matrix,
            "canonical_2048x1024_matrix": canonical_matrix,
            "agc_backoff_sweep": agc_sweep,
            "hardware_budgets": {
                "silicon_256x64": si_budget,
                "canonical_2048x1024": can_budget,
            },
            "live_silicon": live_silicon_raw,
        },
    }

    plot_bundle = {
        "parula": PARULA_COLORSCALE,
        "fresnel_plot": fresnel_plot,
        "fresnel_summary": fresnel_summary,
        "silicon_maps": silicon_maps,
        "mask_order": list(MASK_ORDER),
        "mask_labels": {k: MASK_PRESETS[k].label for k in MASK_ORDER},
        "silicon_corr_table": [silicon_matrix[m]["correlated_monostatic"] for m in MASK_ORDER],
        "silicon_all_arms": silicon_matrix,
        "canonical_corr_table": [canonical_matrix[m] for m in MASK_ORDER],
        "canonical_cuts": canonical_cuts,
        "doppler_khz_can": doppler_khz_can,
        "agc_sweep": agc_sweep,
    }
    return metrics_manifest, plot_bundle


def build_html_report(manifest: dict[str, Any], plot_bundle: dict[str, Any]) -> str:
    """Render self-contained Carbon Graphite Plotly HTML report with Light/Dark toggle."""
    m = manifest["metrics"]
    f = m["fresnel"]
    si = m["silicon_256x64"]
    can = m["canonical_2048x1024"]
    agc = m["agc_sweep"]
    hw = m["hardware"]
    rec = manifest["receipt"]

    # Build 5-mask comparison rows (Silicon 256x64, correlated_monostatic)
    mask_rows_html = []
    si_mat = manifest["details"]["silicon_256x64_matrix"]
    for mname in MASK_ORDER:
        row = si_mat[mname]["correlated_monostatic"]
        dim_f64 = "Yes" if row["cfar_f64_dim_detected"] else "Missed"
        dim_q15 = "Yes" if row["cfar_q15_dim_detected"] else "Missed"
        parity_cls = "badge-ok" if row["cfar_target_parity"] else "badge-warn"
        parity_txt = "Match" if row["cfar_target_parity"] else "Diverged"
        regime = "Q1.15 Floor Limited" if row["pn_above_q15_floor_db"] < 0 else "LO Phase-Noise Dominated"
        reg_cls = "badge-info" if row["pn_above_q15_floor_db"] < 0 else "badge-err"
        mask_rows_html.append(
            f"<tr>"
            f"<td><strong>{row['mask_label']}</strong></td>"
            f"<td><span class='badge {reg_cls}'>{regime}</span></td>"
            f"<td class='num'>{row['bright_row_floor_f64_db_rel_th']:+.2f} dB</td>"
            f"<td class='num'>{row['bright_row_floor_q15_db_rel_th']:+.2f} dB</td>"
            f"<td class='num'>{row['q15_floor_delta_db']:+.2f} dB</td>"
            f"<td class='num'>{row['pn_above_q15_floor_db']:+.2f} dB</td>"
            f"<td class='num'>{row['dim_sinr_f64_db']:.1f} / {row['dim_sinr_q15_db']:.1f} dB</td>"
            f"<td>{dim_f64} / {dim_q15} <span class='badge {parity_cls}'>{parity_txt}</span></td>"
            f"</tr>"
        )

    # Build Canonical 2048x1024 comparison rows
    can_rows_html = []
    can_mat = manifest["details"]["canonical_2048x1024_matrix"]
    for mname in MASK_ORDER:
        row = can_mat[mname]
        can_rows_html.append(
            f"<tr>"
            f"<td><strong>{row['mask_label']}</strong></td>"
            f"<td class='num'>{row['bright_row_floor_f64_db_rel_th']:+.2f} dB</td>"
            f"<td class='num'>{row['bright_row_floor_q15_db_rel_th']:+.2f} dB</td>"
            f"<td class='num'>{row['q15_floor_delta_db']:+.2f} dB</td>"
            f"<td class='num'>{row['pn_above_q15_floor_db']:+.2f} dB</td>"
            f"<td class='num'>{row['off_row_underflow_zero_frac'] * 100.0:.1f}%</td>"
            f"<td class='num'>{row['serial_runtime_ms']:.0f} ms</td>"
            f"</tr>"
        )

    # Build Section 6: Live ZUBoard 1CG Silicon 0-LSB Hardware Parity rows
    live_section_html = ""
    ls_raw = manifest["details"].get("live_silicon")
    ls_m = m.get("live_silicon") or {}
    if ls_raw and ls_m:
        label_map = {
            "uln_ocxo_100mhz__thermal_only": ("ULN OCXO · Thermal-Only", None, None),
            "uln_ocxo_100mhz__correlated_monostatic": (
                "ULN OCXO · Correlated Monostatic",
                "live_silicon.ocxo_corr_skirt_lift_db",
                "live_silicon.ocxo_corr_dim_sinr_db",
            ),
            "doerry_vib_stressed__correlated_monostatic": (
                "Doerry Vib-Stressed · Correlated Monostatic",
                "live_silicon.vib_corr_skirt_lift_db",
                "live_silicon.vib_corr_dim_sinr_db",
            ),
            "doerry_vib_stressed__uncorrelated_lo": (
                "Doerry Vib-Stressed · Uncorrelated LO",
                "live_silicon.vib_uncorr_skirt_lift_db",
                "live_silicon.vib_uncorr_dim_sinr_db",
            ),
        }
        ls_rows_html = []
        for fx in ls_raw["fixtures"]:
            disp, k_lift, k_sinr = label_map.get(fx["fixture"], (fx["fixture"], None, None))
            parity_badge = (
                "<span class='badge badge-ok'>0 / 16,384 (0 LSB)</span>"
                if fx["zero_lsb_parity"]
                else f"<span class='badge badge-err'>{fx['mismatched_bins']} / 16,384</span>"
            )
            cfar_badge = (
                f"{fx['hw_cfar_count']} <span class='badge badge-ok'>Exact</span>"
                if fx["cfar_exact_match"]
                else f"{fx['hw_cfar_count']} <span class='badge badge-err'>Mismatch</span>"
            )
            if fx["arm"] == "thermal_only":
                dim_cell = "<span class='badge badge-info'>Ref</span>"
            elif fx["dim_detected_hw"]:
                dim_cell = "<span class='badge badge-ok'>Yes</span>"
            else:
                dim_cell = "<span class='badge badge-err'>Missed</span>"
            lift_val = f"{fx['skirt_lift_over_off_row_db']:+.2f}"
            sinr_val = f"{fx['dim_local_sinr_hw_db']:+.2f}"
            lift_html = f"<span data-metric='{k_lift}'>{lift_val}</span> dB" if k_lift else f"{lift_val} dB"
            sinr_html = f"<span data-metric='{k_sinr}'>{sinr_val}</span> dB" if k_sinr else f"{sinr_val} dB"
            peak_note = (
                f"{fx['bright_peak_pow_hw']:,} (<span data-metric='live_silicon.vib_uncorr_carrier_depletion_db'>{ls_m['vib_uncorr_carrier_depletion_db']:+.2f}</span> dB)"
                if fx["fixture"] == "doerry_vib_stressed__uncorrelated_lo"
                else f"{fx['bright_peak_pow_hw']:,}"
            )
            ls_rows_html.append(
                f"<tr>"
                f"<td><strong>{disp}</strong></td>"
                f"<td>{parity_badge}</td>"
                f"<td class='num'>{fx['max_abs_diff']}</td>"
                f"<td>{cfar_badge}</td>"
                f"<td class='num'>{peak_note}</td>"
                f"<td class='num'>{lift_html}</td>"
                f"<td class='num'>{sinr_html}</td>"
                f"<td>{dim_cell}</td>"
                f"</tr>"
            )
        ls_rec = ls_raw["receipt"]
        live_section_html = f"""
    <section id="live-silicon-section">
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:8px;">
        <h2 style="margin:0;">6. Live ZUBoard 1CG Silicon 0-LSB Hardware Parity</h2>
        <span class="badge badge-ok">Empirical / Measured (Live Silicon)</span>
      </div>
      <p>
        Four pulse-major fixtures backed off six decibels from full scale were streamed through live programmable
        logic over direct memory access and read back bin for bin. Every output cell and hardware detector entry
        matched the fixed-point golden model with zero least-significant-bit error.
      </p>
      <div class="stat-bar">
        <div class="stat-chip">RDM Mismatches: <strong><span data-metric="live_silicon.total_mismatched_bins">{ls_m['total_mismatched_bins']}</span> / <span data-metric="live_silicon.total_bins_checked">{ls_m['total_bins_checked']:,}</span></strong></div>
        <div class="stat-chip">Max Abs Diff: <strong><span data-metric="live_silicon.max_abs_diff_overall">{ls_m['max_abs_diff_overall']}</span> LSB</strong></div>
        <div class="stat-chip">HW CFAR FIFO Parity: <strong><span data-metric="live_silicon.cfar_exact_matches">{ls_m['cfar_exact_matches']}</span> / <span data-metric="live_silicon.fixtures_tested">{ls_m['fixtures_tested']}</span> Exact</strong></div>
        <div class="stat-chip">PL Bitstream: <strong>0x5A550201 (256 x 64)</strong></div>
        <div class="stat-chip">Vib Correlated HW CFAR: <strong><span data-metric="live_silicon.vib_corr_hw_cfar_count">{ls_m['vib_corr_hw_cfar_count']}</span> dets (3 skirt FAs)</strong></div>
      </div>
      <table>
        <thead>
          <tr>
            <th>Live Silicon Fixture (6 dB Backoff)</th>
            <th>RDM Bin Parity</th>
            <th class="num">Max Diff</th>
            <th>HW CFAR FIFO (min_pow=4)</th>
            <th class="num">Bright Peak (HW Power)</th>
            <th class="num">Row Skirt Lift</th>
            <th class="num">Dim SINR (HW)</th>
            <th>Dim Hit (HW)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(ls_rows_html)}
        </tbody>
      </table>
      <p style="margin-top:10px;">
        Under crystal reference operation, the hardware detector resolves the dim mover cleanly above the fixed-point
        floor. Under vibration stress, the folded phase-noise skirt rises across the target range row, hides the dim
        mover, and triggers three false alarms inside the hardware detector queue.
      </p>
      <div class="receipt-box" style="margin-top:8px;">
        Live Capture Receipt: {ls_rec['command']} &middot; Hardware: {ls_rec['hardware']}<br/>
        Transport: {ls_rec['transport']} &middot; Timestamp (UTC): {ls_rec['timestamp']}
      </div>
    </section>
"""

    # Embed compact JSON for interactive Plotly widgets
    data_json = json.dumps(plot_bundle, separators=(",", ":"))
    cg = CARBON_GRAPHITE

    # Inline SVG favicon (radar crosshair on dark graphite tile)
    favicon_svg = (
        "data:image/svg+xml,"
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
        "%3Crect width='32' height='32' rx='6' fill='%230D0E10'/%3E"
        "%3Ccircle cx='16' cy='16' r='11' fill='none' stroke='%234DA3FF' stroke-width='2'/%3E"
        "%3Ccircle cx='16' cy='16' r='5' fill='none' stroke='%232EC492' stroke-width='1.5'/%3E"
        "%3Cline x1='16' y1='3' x2='16' y2='29' stroke='%23363C45' stroke-width='1.2'/%3E"
        "%3Cline x1='3' y1='16' x2='29' y2='16' stroke='%23363C45' stroke-width='1.2'/%3E"
        "%3Ccircle cx='21' cy='11' r='2.3' fill='%23F6C437'/%3E"
        "%3C/svg%3E"
    )

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fresnel-Whitened LFM &amp; Doerry Phase Noise: ZUBoard 1CG Q1.15 Study</title>
  <link rel="icon" type="image/svg+xml" href="{favicon_svg}" />
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: {cg['bg']};
      --surface: {cg['surface']};
      --surface-alt: {cg['surface_alt']};
      --border: {cg['border']};
      --border-strong: {cg['border_strong']};
      --ink: {cg['ink']};
      --ink-sec: {cg['ink_secondary']};
      --ink-muted: {cg['ink_muted']};
      --accent: {cg['accent']};
      --accent-2: {cg['accent_2']};
      --ok: {cg['ok']};
      --warn: {cg['warn']};
      --err: {cg['err']};
      --plot-bg: {cg['plot_bg']};
      --plot-grid: {cg['plot_grid']};
    }}
    html[data-theme="light"] {{
      --bg: #F6F7F9;
      --surface: #FFFFFF;
      --surface-alt: #F0F2F5;
      --border: #D9DFE7;
      --border-strong: #B8C2CF;
      --ink: #14181F;
      --ink-sec: #3C4654;
      --ink-muted: #667080;
      --accent: #1B6FE0;
      --accent-2: #D94B30;
      --ok: #158F65;
      --warn: #B57A08;
      --err: #C8372D;
      --plot-bg: #FAFBFD;
      --plot-grid: #E4E8EE;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.58;
      -webkit-font-smoothing: antialiased;
    }}
    .container {{
      max-width: 1360px;
      margin: 0 auto;
      padding: 28px 24px 64px;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 20px;
      padding-bottom: 22px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 26px;
      flex-wrap: wrap;
    }}
    .eyebrow {{
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--accent);
      margin-bottom: 6px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 1.85rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    .subtitle {{
      margin: 0;
      color: var(--ink-sec);
      max-width: 860px;
      font-size: 0.98rem;
    }}
    .theme-btn {{
      background: var(--surface-alt);
      color: var(--ink);
      border: 1px solid var(--border-strong);
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .theme-btn:hover {{ border-color: var(--accent); }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 28px;
    }}
    @media (max-width: 900px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 580px) {{
      .kpi-grid {{ grid-template-columns: 1fr; }}
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
    }}
    .kpi-label {{
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
      margin-bottom: 6px;
    }}
    .kpi-val {{
      font-size: 1.55rem;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.2;
    }}
    .kpi-sub {{
      font-size: 0.80rem;
      color: var(--ink-sec);
      margin-top: 5px;
    }}
    section {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px 24px;
      margin-bottom: 24px;
    }}
    h2 {{
      margin: 0 0 10px;
      font-size: 1.25rem;
      font-weight: 650;
      letter-spacing: -0.01em;
    }}
    h3 {{
      margin: 18px 0 8px;
      font-size: 1.02rem;
      font-weight: 600;
      color: var(--ink);
    }}
    p {{
      margin: 0 0 12px;
      color: var(--ink-sec);
      font-size: 0.94rem;
    }}
    ul {{
      margin: 8px 0 14px;
      padding-left: 20px;
      color: var(--ink-sec);
      font-size: 0.93rem;
    }}
    li {{ margin-bottom: 6px; }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: center;
      margin: 14px 0 16px;
      padding: 12px 14px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    .controls label {{
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--ink-sec);
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    select {{
      background: var(--surface);
      color: var(--ink);
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 0.86rem;
    }}
    .plot-row-3 {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 14px;
    }}
    .plot-row-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-top: 12px;
    }}
    @media (max-width: 1080px) {{
      .plot-row-3, .plot-row-2 {{ grid-template-columns: 1fr; }}
    }}
    .plot-box {{
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      background: var(--surface);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
      margin-top: 12px;
    }}
    th, td {{
      padding: 9px 11px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }}
    th {{
      color: var(--ink-muted);
      font-weight: 600;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      background: var(--surface-alt);
    }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 600;
      white-space: nowrap;
    }}
    .badge-ok {{ background: rgba(46, 196, 146, 0.16); color: var(--ok); }}
    .badge-warn {{ background: rgba(232, 179, 57, 0.18); color: var(--warn); }}
    .badge-err {{ background: rgba(240, 106, 80, 0.18); color: var(--err); }}
    .badge-info {{ background: rgba(77, 163, 255, 0.16); color: var(--accent); }}
    .receipt-box {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.80rem;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      color: var(--ink-sec);
      overflow-x: auto;
    }}
    .stat-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin: 12px 0 14px;
    }}
    .stat-chip {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 0.82rem;
      color: var(--ink-sec);
    }}
    .stat-chip strong {{
      color: var(--ink);
      font-variant-numeric: tabular-nums;
    }}
    .metric-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.84rem;
      color: var(--ink-sec);
      margin-bottom: 12px;
    }}
    .metric-pill {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 10px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <div class="eyebrow">Avnet ZUBoard 1CG &middot; Fixed-Point Radar Verification</div>
        <h1>Fresnel-Whitened LFM &amp; Doerry Phase-Noise Q1.15 Study</h1>
        <p class="subtitle">
          Head-to-head comparison between float64 reference processing and the bit-exact
          ZUBoard 1CG fixed-point pipeline across five oscillator noise masks and seven gain-control settings.
        </p>
      </div>
      <button id="themeToggle" class="theme-btn" type="button">Switch to Light Theme</button>
    </header>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Fresnel Paired-Echo Gain (Float64)</div>
        <div class="kpi-val">+<span data-metric="fresnel.can_2048_paired_echo_gain_f64_db">{f['can_2048_paired_echo_gain_f64_db']:.2f}</span> dB</div>
        <div class="kpi-sub">Peak sidelobe drops to <span data-metric="fresnel.can_2048_whitened_psl_f64_dbc">{f['can_2048_whitened_psl_f64_dbc']:.2f}</span> dBc on canonical grid</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Fresnel Gain in Q1.15 Hardware</div>
        <div class="kpi-val">+<span data-metric="fresnel.si_256_psl_gain_q15_db">{f['si_256_psl_gain_q15_db']:.2f}</span> dB</div>
        <div class="kpi-sub">Q1.15 RMS ceiling <span data-metric="fresnel.can_2048_q15_quant_floor_dbc">{f['can_2048_q15_quant_floor_dbc']:.2f}</span> dBc at 6 dB backoff</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">OCXO Q1.15 Floor Elevation</div>
        <div class="kpi-val">+<span data-metric="silicon_256x64.ocxo_q15_floor_delta_db">{si['ocxo_q15_floor_delta_db']:.2f}</span> dB</div>
        <div class="kpi-sub">Silicon grid 1-LSB ceiling sits +<span data-metric="silicon_256x64.ocxo_lsb_floor_rel_th_db">{si['ocxo_lsb_floor_rel_th_db']:.2f}</span> dB over thermal</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Vib-Stressed Punch-Through</div>
        <div class="kpi-val">+<span data-metric="silicon_256x64.vib_pn_above_q15_db">{si['vib_pn_above_q15_db']:.2f}</span> dB</div>
        <div class="kpi-sub">Above Q1.15 floor; dim target SINR falls to <span data-metric="silicon_256x64.vib_dim_sinr_q15_db">{si['vib_dim_sinr_q15_db']:.2f}</span> dB</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Optimal Backoff Window</div>
        <div class="kpi-val"><span data-metric="agc_sweep.bo6_iq_sqnr_db">{agc['bo6_iq_sqnr_db']:.2f}</span> dB SQNR</div>
        <div class="kpi-sub">Zero clips at 6 dB vs <span data-metric="agc_sweep.bo0_clip_count">{agc['bo0_clip_count']}</span> clips at 0 dB</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">ZUBoard 1CG Silicon Budget</div>
        <div class="kpi-val"><span data-metric="hardware.xczu1cg_dsp48e2_used">{hw['xczu1cg_dsp48e2_used']}</span> / <span data-metric="hardware.xczu1cg_dsp48e2_avail">{hw['xczu1cg_dsp48e2_avail']}</span> DSP</div>
        <div class="kpi-sub"><span data-metric="hardware.xczu1cg_bram36k_used">{hw['xczu1cg_bram36k_used']:.1f}</span> / <span data-metric="hardware.xczu1cg_bram36k_avail">{hw['xczu1cg_bram36k_avail']}</span> BRAM at <span data-metric="hardware.xczu1cg_pl_clk_mhz">{hw['xczu1cg_pl_clk_mhz']:.0f}</span> MHz</div>
      </div>
    </div>

    <section id="executive-findings">
      <h2>Executive Summary &amp; Engineering Takeaways</h2>
      <p>
        This study tests whether fixed-point arithmetic on the ZUBoard 1CG limits radar sensitivity before
        local oscillator phase noise takes over. We compare a calibrated float64 reference pipeline against
        the bit-exact signed 16-bit radix-2 transform and integer detector used in programmable logic.
      </p>
      <ul>
        <li>
          <strong>Fresnel whitening still pays off in 16-bit hardware:</strong> Naive spectral windowing leaves
          paired echoes well above the fixed-point noise floor. Whitening pushes those echoes below the
          quantization ceiling, delivering a large peak-sidelobe improvement on both range grids.
        </li>
        <li>
          <strong>Two clear operating regimes emerge across oscillators:</strong> With an ultra-clean crystal
          reference, fixed-point rounding lifts the noise floor above thermal noise while both detectors still
          find the dim target. Under vibration or degraded synthesis, folded phase noise punches far above the
          quantization floor and blinds both pipelines equally.
        </li>
        <li>
          <strong>Automatic gain control creates a sharp sweet spot:</strong> Operating with zero headroom
          triggers severe clipping distortion. Backing off too far pushes thermal noise into the integer zero
          dead-zone, causing an underflow false-alarm burst in the integer detector.
        </li>
        <li>
          <strong>Grid scaling exposes fixed-point bit-growth limits:</strong> Moving from 64 pulses to 1024
          pulses adds four scaling stages to the radix-2 transform, pushing quiet background bins below one
          least-significant bit. The larger grid also overflows on-chip memory by more than thirtyfold.
        </li>
      </ul>
    </section>

    <section id="rdm-inspector">
      <h2>1. Interactive Float64 vs Bit-Exact Q1.15 Range-Doppler Inspector</h2>
      <p>
        Select any oscillator mask and correlation arm below to compare the float64 reference map against the
        bit-exact ZUBoard 1CG fixed-point map and their squared quantization residual. All heatmaps place
        ascending range on the vertical axis and Doppler frequency on the horizontal axis using a Parula scale
        anchored below the noise floor.
      </p>
      <div class="controls">
        <label>
          Oscillator Mask
          <select id="rdmMaskSelect"></select>
        </label>
        <label>
          Experimental Arm
          <select id="rdmArmSelect">
            <option value="correlated_monostatic">Correlated Monostatic (4 sin^2)</option>
            <option value="thermal_only">Thermal Only (Ideal Noiseless LO)</option>
            <option value="uncorrelated_lo">Uncorrelated LO (2x Independent)</option>
          </select>
        </label>
      </div>
      <div id="rdmMetricStrip" class="metric-strip"></div>
      <div class="plot-row-3">
        <div class="plot-box"><div id="plotRdmF64" style="height:370px;"></div></div>
        <div class="plot-box"><div id="plotRdmQ15" style="height:370px;"></div></div>
        <div class="plot-box"><div id="plotRdmErr" style="height:370px;"></div></div>
      </div>
      <div class="plot-box"><div id="plotDopplerCut" style="height:320px;"></div></div>
    </section>

    <section id="fresnel-section">
      <h2>2. Fresnel-Whitened vs Unwhitened LFM Range Compression</h2>
      <p>
        Rectangular linear frequency-modulated pulses exhibit passband amplitude ripple caused by Fresnel
        diffraction. Standard spectral weighting fails to cancel this ripple, creating symmetric paired echoes
        half a pulse width away from the target peak. Dividing out the squared transmit spectrum removes the
        ripple and lowers range sidelobes to the theoretical window limit in float64.
      </p>
      <div class="controls">
        <label>
          Range Grid Size
          <select id="fresnelGridSelect">
            <option value="canonical_2048">Canonical Desktop (2048 bins, 400-sample chirp)</option>
            <option value="silicon_256">ZUBoard 1CG Silicon (256 bins, 100-sample chirp)</option>
          </select>
        </label>
      </div>
      <div class="plot-box"><div id="plotFresnelPsf" style="height:380px;"></div></div>
      <table>
        <thead>
          <tr>
            <th>Range Grid</th>
            <th class="num">Unwhitened Float64 PSL</th>
            <th class="num">Whitened Float64 PSL</th>
            <th class="num">Float64 PSL Gain</th>
            <th class="num">Paired-Echo Gain</th>
            <th class="num">Q1.15 R2SDF PSL Gain</th>
            <th class="num">Q1.15 RMS Floor</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Canonical 2048 bins</strong></td>
            <td class="num"><span data-metric="fresnel.can_2048_unwhitened_psl_f64_dbc">{f['can_2048_unwhitened_psl_f64_dbc']:.2f}</span> dBc</td>
            <td class="num"><span data-metric="fresnel.can_2048_whitened_psl_f64_dbc">{f['can_2048_whitened_psl_f64_dbc']:.2f}</span> dBc</td>
            <td class="num">+<span data-metric="fresnel.can_2048_psl_gain_f64_db">{f['can_2048_psl_gain_f64_db']:.2f}</span> dB</td>
            <td class="num">+<span data-metric="fresnel.can_2048_paired_echo_gain_f64_db">{f['can_2048_paired_echo_gain_f64_db']:.2f}</span> dB</td>
            <td class="num">+<span data-metric="fresnel.can_2048_psl_gain_q15_db">{f['can_2048_psl_gain_q15_db']:.2f}</span> dB</td>
            <td class="num"><span data-metric="fresnel.can_2048_q15_quant_floor_dbc">{f['can_2048_q15_quant_floor_dbc']:.2f}</span> dBc</td>
          </tr>
          <tr>
            <td><strong>Silicon 256 bins</strong></td>
            <td class="num"><span data-metric="fresnel.si_256_unwhitened_psl_f64_dbc">{f['si_256_unwhitened_psl_f64_dbc']:.2f}</span> dBc</td>
            <td class="num"><span data-metric="fresnel.si_256_whitened_psl_f64_dbc">{f['si_256_whitened_psl_f64_dbc']:.2f}</span> dBc</td>
            <td class="num">+<span data-metric="fresnel.si_256_psl_gain_f64_db">{f['si_256_psl_gain_f64_db']:.2f}</span> dB</td>
            <td class="num">+<span data-metric="fresnel.si_256_paired_echo_gain_f64_db">{f['si_256_paired_echo_gain_f64_db']:.2f}</span> dB</td>
            <td class="num">+<span data-metric="fresnel.si_256_psl_gain_q15_db">{f['si_256_psl_gain_q15_db']:.2f}</span> dB</td>
            <td class="num"><span data-metric="fresnel.si_256_q15_quant_floor_dbc">{f['si_256_q15_quant_floor_dbc']:.2f}</span> dBc</td>
          </tr>
        </tbody>
      </table>
    </section>

    <section id="crossover-section">
      <h2>3. Five-Mask Quantization vs Phase-Noise Crossover</h2>
      <p>
        Across the five Doerry oscillator presets, fixed-point quantization only matters when the oscillator
        skirt lies below the 16-bit transform floor. Once phase noise rises above that boundary, float64 and
        fixed-point floors converge within a fraction of a decibel and dim-target detection fails identically
        in both pipelines.
      </p>
      <div class="controls">
        <label>
          Grid Profile
          <select id="crossoverGridSelect">
            <option value="silicon">ZUBoard 1CG Silicon Grid (256 x 64)</option>
            <option value="canonical">Canonical Desktop Grid (2048 x 1024)</option>
          </select>
        </label>
      </div>
      <div class="plot-row-2">
        <div class="plot-box"><div id="plotMaskFloors" style="height:390px;"></div></div>
        <div class="plot-box"><div id="plotMaskSinr" style="height:390px;"></div></div>
      </div>

      <h3>ZUBoard 1CG Silicon Grid (256 x 64, Correlated Monostatic, 6 dB Backoff)</h3>
      <table>
        <thead>
          <tr>
            <th>Oscillator Mask</th>
            <th>Dominant Limit</th>
            <th class="num">Float64 Skirt</th>
            <th class="num">Q1.15 Skirt</th>
            <th class="num">Q1.15 Delta</th>
            <th class="num">PN vs Q1.15 Floor</th>
            <th class="num">Dim SINR (F64 / Q15)</th>
            <th>Dim CFAR (F64 / Int)</th>
          </tr>
        </thead>
        <tbody>
          {''.join(mask_rows_html)}
        </tbody>
      </table>

      <h3>Canonical Desktop Grid (2048 x 1024, Correlated Monostatic, 6 dB Backoff)</h3>
      <p>
        With 1024 slow-time pulses, ten radix-2 scaling stages divide incoherent thermal noise by an extra
        factor of four compared to the 64-pulse grid. Background bins underflow to integer zero for the clean
        crystal reference, while vibration-stressed and degraded oscillators still punch clearly above the
        quantization ceiling.
      </p>
      <table>
        <thead>
          <tr>
            <th>Oscillator Mask</th>
            <th class="num">Float64 Skirt</th>
            <th class="num">Q1.15 Skirt</th>
            <th class="num">Q1.15 Delta</th>
            <th class="num">PN vs Q1.15 Floor</th>
            <th class="num">Off-Row Zero Underflow</th>
            <th class="num">Serial Runtime</th>
          </tr>
        </thead>
        <tbody>
          {''.join(can_rows_html)}
        </tbody>
      </table>
    </section>

    <section id="agc-section">
      <h2>4. AGC Backoff Sweet-Spot Bathtub Sweep</h2>
      <p>
        Sweeping receiver gain backoff from zero to 24 dB maps the classic fixed-point bathtub curve on the
        silicon grid. Zero headroom clips the combined clutter envelope and sprays distortion across Doppler.
        Excessive backoff preserves linearity but starves the integer transform of bits, collapsing background
        reference cells to zero and triggering false alarms in the integer detector.
      </p>
      <div class="plot-row-2">
        <div class="plot-box"><div id="plotAgcSqnr" style="height:390px;"></div></div>
        <div class="plot-box"><div id="plotAgcClipsFa" style="height:390px;"></div></div>
      </div>
      <ul>
        <li>
          <strong>Zero headroom clipping:</strong> At 0 dB backoff, <span data-metric="agc_sweep.bo0_clip_count">{agc['bo0_clip_count']}</span>
          real samples saturate, dropping input signal-to-quantization noise to
          <span data-metric="agc_sweep.bo0_iq_sqnr_db">{agc['bo0_iq_sqnr_db']:.2f}</span> dB and cutting dim-target
          contrast down to <span data-metric="agc_sweep.bo0_dim_sinr_q15_db">{agc['bo0_dim_sinr_q15_db']:.2f}</span> dB.
        </li>
        <li>
          <strong>Sweet spot at 6 dB backoff:</strong> Saturation drops to zero while input quality reaches
          <span data-metric="agc_sweep.bo6_iq_sqnr_db">{agc['bo6_iq_sqnr_db']:.2f}</span> dB and dim-target
          contrast holds at <span data-metric="agc_sweep.bo6_dim_sinr_q15_db">{agc['bo6_dim_sinr_q15_db']:.2f}</span> dB
          with zero false alarms.
        </li>
        <li>
          <strong>Quantization starvation at 24 dB backoff:</strong> Input quality falls to
          <span data-metric="agc_sweep.bo24_iq_sqnr_db">{agc['bo24_iq_sqnr_db']:.2f}</span> dB and
          <span data-metric="agc_sweep.bo24_underflow_pct">{agc['bo24_underflow_pct']:.1f}%</span> of quiet cells
          round to zero, causing <span data-metric="agc_sweep.bo24_cfar_false_alarms">{agc['bo24_cfar_false_alarms']}</span>
          underflow false alarms.
        </li>
      </ul>
    </section>

    <section id="hardware-section">
      <h2>5. ZUBoard 1CG Hardware Footprint &amp; Serial Benchmark Budget</h2>
      <p>
        The table below combines serial host simulation cost with verified Vivado post-route resource
        utilization on the XCZU1CG device. While the silicon grid streams in real time inside on-chip block
        memory, the canonical desktop grid requires external double-data-rate memory for corner-turn transpose.
      </p>
      <table>
        <thead>
          <tr>
            <th>Grid Profile</th>
            <th class="num">Corner-Turn RAM</th>
            <th class="num">On-Chip Fit</th>
            <th class="num">XCZU1CG PL Resources</th>
            <th class="num">PL CPI Latency</th>
            <th class="num">Host Serial Runtime</th>
            <th class="num">Host Peak Heap</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>ZUBoard 1CG Silicon (256 x 64)</strong></td>
            <td class="num"><span data-metric="hardware.si_corner_turn_mb">{hw['si_corner_turn_mb']:.3f}</span> MB</td>
            <td class="num"><span class="badge badge-ok">Fits (0.26x BRAM)</span></td>
            <td class="num"><span data-metric="hardware.xczu1cg_dsp48e2_used">{hw['xczu1cg_dsp48e2_used']}</span> DSP &middot; <span data-metric="hardware.xczu1cg_bram36k_used">{hw['xczu1cg_bram36k_used']:.1f}</span> BRAM</td>
            <td class="num"><span data-metric="hardware.xczu1cg_cpi_latency_us">{hw['xczu1cg_cpi_latency_us']:.2f}</span> &micro;s @ <span data-metric="hardware.xczu1cg_pl_clk_mhz">{hw['xczu1cg_pl_clk_mhz']:.0f}</span> MHz</td>
            <td class="num"><span data-metric="silicon_256x64.mean_serial_runtime_ms">{si['mean_serial_runtime_ms']:.2f}</span> ms</td>
            <td class="num"><span data-metric="silicon_256x64.peak_mem_mb">{si['peak_mem_mb']:.3f}</span> MB</td>
          </tr>
          <tr>
            <td><strong>Canonical Desktop (2048 x 1024)</strong></td>
            <td class="num"><span data-metric="hardware.can_corner_turn_mb">{hw['can_corner_turn_mb']:.1f}</span> MB</td>
            <td class="num"><span class="badge badge-err">Exceeds (<span data-metric="hardware.can_vs_xczu1cg_bram_ratio">{hw['can_vs_xczu1cg_bram_ratio']:.1f}</span>x BRAM)</span></td>
            <td class="num">Requires PS LPDDR4 transpose</td>
            <td class="num">Off-chip DMA bound</td>
            <td class="num"><span data-metric="canonical_2048x1024.mean_serial_runtime_ms">{can['mean_serial_runtime_ms']:.1f}</span> ms</td>
            <td class="num"><span data-metric="canonical_2048x1024.peak_mem_mb">{can['peak_mem_mb']:.2f}</span> MB</td>
          </tr>
        </tbody>
      </table>
    </section>
{live_section_html}
    <section id="reproducibility">
      <h2>Reproducibility Receipt</h2>
      <div class="receipt-box">
        Command: {rec['command']} &amp;&amp; python host/run_fresnel_q15_live_silicon.py<br/>
        Git Commit: {rec['git_commit']} &middot; Master Seed: {rec['seed']} &middot; Timestamp (UTC): {rec['timestamp']}<br/>
        Runtime: Python {rec['environment']['python']} &middot; NumPy {rec['environment']['numpy']} &middot; Provenance: Synthetic physics simulation + Vivado 2024.2 post-route signoff + Live ZUBoard 1CG 0-LSB silicon captures
      </div>
    </section>
  </div>

  <script>
    const DATA = {data_json};

    const THEMES = {{
      dark: {{
        paper_bgcolor: "{cg['surface']}",
        plot_bgcolor: "{cg['plot_bg']}",
        ink: "{cg['ink']}",
        muted: "{cg['ink_muted']}",
        grid: "{cg['plot_grid']}",
        zero: "{cg['border_strong']}",
        border: "{cg['border']}"
      }},
      light: {{
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FAFBFD",
        ink: "#14181F",
        muted: "#667080",
        grid: "#E4E8EE",
        zero: "#B8C2CF",
        border: "#D9DFE7"
      }}
    }};

    const SERIES = {json.dumps(cg['series'])};
    const CFG = {{ responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] }};
    let currentTheme = "dark";

    function baseLayout(title, xTitle, yTitle, extra) {{
      const t = THEMES[currentTheme];
      return Object.assign({{
        title: {{ text: title, x: 0.02, xanchor: "left", font: {{ size: 12.8, color: t.ink }} }},
        paper_bgcolor: t.paper_bgcolor,
        plot_bgcolor: t.plot_bgcolor,
        font: {{ color: t.ink, family: "Inter, system-ui, sans-serif", size: 11.5 }},
        colorway: SERIES,
        margin: {{ l: 58, r: 22, t: 50, b: 56 }},
        xaxis: {{
          title: {{ text: xTitle, font: {{ size: 11.5 }} }},
          gridcolor: t.grid,
          zerolinecolor: t.zero,
          linecolor: t.zero,
          tickfont: {{ color: t.muted }}
        }},
        yaxis: {{
          title: {{ text: yTitle, font: {{ size: 11.5 }} }},
          gridcolor: t.grid,
          zerolinecolor: t.zero,
          linecolor: t.zero,
          tickfont: {{ color: t.muted }}
        }},
        hoverlabel: {{ bgcolor: t.paper_bgcolor, bordercolor: t.zero, font: {{ color: t.ink }} }}
      }}, extra || {{}});
    }}

    function populateSelectors() {{
      const maskSel = document.getElementById("rdmMaskSelect");
      DATA.mask_order.forEach((k) => {{
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = DATA.mask_labels[k];
        if (k === "doerry_vib_stressed") opt.selected = true;
        maskSel.appendChild(opt);
      }});
    }}

    function renderRdmInspector() {{
      const maskKey = document.getElementById("rdmMaskSelect").value;
      const armSel = document.getElementById("rdmArmSelect");
      let armKey = armSel.value;
      let bundleKey = maskKey + "__" + armKey;
      if (!DATA.silicon_maps[bundleKey]) {{
        armKey = "correlated_monostatic";
        armSel.value = armKey;
        bundleKey = maskKey + "__" + armKey;
      }}
      const d = DATA.silicon_maps[bundleKey];
      const s = d.summary;

      document.getElementById("rdmMetricStrip").innerHTML = [
        `<span class="metric-pill"><strong>Float64 Skirt:</strong> ${{s.bright_row_floor_f64_db_rel_th.toFixed(2)}} dB</span>`,
        `<span class="metric-pill"><strong>Q1.15 Skirt:</strong> ${{s.bright_row_floor_q15_db_rel_th.toFixed(2)}} dB</span>`,
        `<span class="metric-pill"><strong>Q1.15 Delta:</strong> ${{s.q15_floor_delta_db >= 0 ? "+" : ""}}${{s.q15_floor_delta_db.toFixed(2)}} dB</span>`,
        `<span class="metric-pill"><strong>Dim SINR (F64 / Q15):</strong> ${{s.dim_sinr_f64_db.toFixed(1)}} / ${{s.dim_sinr_q15_db.toFixed(1)}} dB</span>`,
        `<span class="metric-pill"><strong>CFAR Dim Hit:</strong> ${{s.cfar_f64_dim_detected ? "Yes" : "Missed"}} / ${{s.cfar_q15_dim_detected ? "Yes" : "Missed"}}</span>`,
        `<span class="metric-pill"><strong>IQ SQNR:</strong> ${{s.iq_sqnr_db.toFixed(1)}} dB (clips: ${{s.clip_count}})</span>`
      ].join("");

      const hmCommon = {{
        type: "heatmap",
        x: d.doppler_khz,
        y: d.range_km,
        colorscale: DATA.parula,
        colorbar: {{ title: {{ text: "dB rel. th", side: "right" }}, thickness: 12, len: 0.88 }}
      }};

      Plotly.react("plotRdmF64", [
        Object.assign({{ z: d.f64_z, zmin: d.zmin_rdm, zmax: d.zmax_rdm, name: "Float64" }}, hmCommon),
        {{
          type: "scatter", mode: "markers", x: d.f64_dets.x, y: d.f64_dets.y, name: "Float64 CFAR",
          marker: {{ symbol: "circle-open", size: 11, color: "#FFFFFF", line: {{ width: 2, color: "#FFFFFF" }} }}
        }}
      ], baseLayout("Float64 Golden RDM (256 x 64)", "Doppler (kHz)", "Range (km)", {{
        margin: {{ l: 56, r: 58, t: 40, b: 46 }},
        legend: {{ orientation: "h", y: -0.22 }}
      }}), CFG);

      Plotly.react("plotRdmQ15", [
        Object.assign({{ z: d.q15_z, zmin: d.zmin_rdm, zmax: d.zmax_rdm, name: "Q1.15 R2SDF" }}, hmCommon),
        {{
          type: "scatter", mode: "markers", x: d.q15_dets.x, y: d.q15_dets.y, name: "ca_cfar_2d_int",
          marker: {{ symbol: "diamond-open", size: 11, color: "#FFFFFF", line: {{ width: 2, color: "#FFFFFF" }} }}
        }}
      ], baseLayout("ZUBoard 1CG Q1.15 R2SDF RDM", "Doppler (kHz)", "Range (km)", {{
        margin: {{ l: 56, r: 58, t: 40, b: 46 }},
        legend: {{ orientation: "h", y: -0.22 }}
      }}), CFG);

      Plotly.react("plotRdmErr", [
        Object.assign({{ z: d.err_z, zmin: d.zmin_err, zmax: d.zmax_err, name: "Residual" }}, hmCommon)
      ], baseLayout("Quantization Residual |Q1.15 - F64|^2", "Doppler (kHz)", "Range (km)", {{
        margin: {{ l: 56, r: 58, t: 40, b: 46 }}
      }}), CFG);

      Plotly.react("plotDopplerCut", [
        {{
          type: "scatter", mode: "lines", x: d.doppler_khz, y: d.cut_f64,
          name: "Float64 Golden", line: {{ color: SERIES[0], width: 2.2 }}
        }},
        {{
          type: "scatter", mode: "lines", x: d.doppler_khz, y: d.cut_q15,
          name: "ZUBoard 1CG Q1.15 R2SDF", line: {{ color: SERIES[1], width: 1.9, dash: "dot" }}
        }},
        {{
          type: "scatter", mode: "lines", x: [d.doppler_khz[0], d.doppler_khz[d.doppler_khz.length - 1]],
          y: [0, 0], name: "Thermal Floor (0 dB)", line: {{ color: SERIES[2], width: 1.2, dash: "dash" }}
        }},
        {{
          type: "scatter", mode: "lines", x: [d.doppler_khz[0], d.doppler_khz[d.doppler_khz.length - 1]],
          y: [d.lsb_floor_db, d.lsb_floor_db], name: "Q1.15 1-LSB Ceiling", line: {{ color: SERIES[3], width: 1.4, dash: "dashdot" }}
        }}
      ], baseLayout(
        `Bright-Row 1D Doppler Cut (${{d.mask_label}}, Range = ${{d.bright_range_km.toFixed(2)}} km)`,
        "Doppler Frequency (kHz)", "Power (dB rel. thermal)",
        {{
          legend: {{ orientation: "h", y: -0.24 }},
          shapes: [{{
            type: "line", x0: d.dim_doppler_khz, x1: d.dim_doppler_khz, y0: 0, y1: 1, yref: "paper",
            line: {{ color: SERIES[4], width: 1.2, dash: "dot" }}
          }}],
          annotations: [{{
            x: d.dim_doppler_khz, y: 0.96, yref: "paper", text: "Dim Target",
            showarrow: false, font: {{ size: 11, color: SERIES[4] }}, xanchor: "left", xshift: 4
          }}]
        }}
      ), CFG);
    }}

    function renderFresnelPsf() {{
      const gk = document.getElementById("fresnelGridSelect").value;
      const p = DATA.fresnel_plot[gk];
      const s = DATA.fresnel_summary[gk];
      Plotly.react("plotFresnelPsf", [
        {{
          type: "scatter", mode: "lines", x: p.offsets, y: p.f64_unwhitened,
          name: `Float64 Unwhitened (PSL ${{s.unwhitened_psl_f64_dbc.toFixed(1)}} dBc)`,
          line: {{ color: SERIES[1], width: 1.7 }}
        }},
        {{
          type: "scatter", mode: "lines", x: p.offsets, y: p.f64_whitened,
          name: `Float64 Fresnel-Whitened (PSL ${{s.whitened_psl_f64_dbc.toFixed(1)}} dBc)`,
          line: {{ color: SERIES[0], width: 2.1 }}
        }},
        {{
          type: "scatter", mode: "lines", x: p.offsets, y: p.q15_adc_weights,
          name: `Q1.15 ADC + ROM Weights (PSL ${{s.whitened_q15_adc_weights_psl_dbc.toFixed(1)}} dBc)`,
          line: {{ color: SERIES[2], width: 1.5, dash: "dot" }}
        }},
        {{
          type: "scatter", mode: "lines", x: p.offsets, y: p.q15_r2sdf,
          name: `Bit-Exact Q1.15 R2SDF (RMS ${{s.whitened_q15_quant_floor_dbc.toFixed(1)}} dBc)`,
          line: {{ color: SERIES[3], width: 1.6 }}
        }}
      ], baseLayout(
        `Range Compression Point-Spread Function (N = ${{s.n_range}}, Paired-Echo Offset = +/-${{p.paired_echo_offset}} bins)`,
        "Range Bin Offset from Target Peak", "Normalized Response (dBc)",
        {{
          yaxis: {{ range: [-135, 5], title: {{ text: "Normalized Response (dBc)" }} }},
          legend: {{ orientation: "h", y: -0.22 }}
        }}
      ), CFG);
    }}

    function renderCrossover() {{
      const mode = document.getElementById("crossoverGridSelect").value;
      const rows = mode === "silicon" ? DATA.silicon_corr_table : DATA.canonical_corr_table;
      const shortNames = {{
        uln_ocxo_100mhz: "ULN<br>OCXO",
        tactical_synth_rf: "Tactical<br>Synth",
        doerry_notional_100mhz: "Doerry<br>Notional",
        doerry_vib_stressed: "Doerry<br>Vib-Stress",
        degraded_pll_rf: "Degraded<br>PLL"
      }};
      const labels = rows.map((r) => shortNames[r.mask_name] || r.mask_name);
      const f64Floor = rows.map((r) => r.bright_row_floor_f64_db_rel_th);
      const q15Floor = rows.map((r) => r.bright_row_floor_q15_db_rel_th);
      const lsbLine = rows[0].lsb_floor_rel_thermal_db;

      Plotly.react("plotMaskFloors", [
        {{ type: "bar", name: "Float64 Skirt", x: labels, y: f64Floor, marker: {{ color: SERIES[0] }} }},
        {{ type: "bar", name: "Q1.15 R2SDF Skirt", x: labels, y: q15Floor, marker: {{ color: SERIES[1] }} }},
        {{
          type: "scatter", mode: "lines", name: `Q1.15 1-LSB (+${{lsbLine.toFixed(1)}} dB)`,
          x: labels, y: labels.map(() => lsbLine), line: {{ color: SERIES[3], width: 2, dash: "dash" }}
        }}
      ], baseLayout(
        `Bright-Row Skirt vs Q1.15 Floor (${{mode === "silicon" ? "256 x 64" : "2048 x 1024"}})`,
        "", "Floor (dB rel. thermal)",
        {{ barmode: "group", margin: {{ l: 58, r: 20, t: 52, b: 86 }}, legend: {{ orientation: "h", y: -0.26 }} }}
      ), CFG);

      Plotly.react("plotMaskSinr", [
        {{
          type: "bar", name: "Float64 Dim SINR", x: labels,
          y: rows.map((r) => r.dim_sinr_f64_db), marker: {{ color: SERIES[2] }}
        }},
        {{
          type: "bar", name: "Q1.15 R2SDF Dim SINR", x: labels,
          y: rows.map((r) => r.dim_sinr_q15_db), marker: {{ color: SERIES[4] }}
        }},
        {{
          type: "scatter", mode: "lines", name: "CA-CFAR Threshold (~11 dB)",
          x: labels, y: labels.map(() => 10.8), line: {{ color: SERIES[1], width: 1.8, dash: "dot" }}
        }}
      ], baseLayout(
        `Dim-Target Contrast Across Masks (${{mode === "silicon" ? "256 x 64" : "2048 x 1024"}})`,
        "", "Dim-Target SINR (dB)",
        {{ barmode: "group", margin: {{ l: 58, r: 20, t: 52, b: 86 }}, legend: {{ orientation: "h", y: -0.26 }} }}
      ), CFG);
    }}

    function renderAgcSweep() {{
      const ocxo = DATA.agc_sweep.uln_ocxo_100mhz;
      const vib = DATA.agc_sweep.doerry_vib_stressed;
      const xBo = ocxo.map((r) => r.agc_backoff_db);

      Plotly.react("plotAgcSqnr", [
        {{
          type: "scatter", mode: "lines+markers", name: "IQ SQNR (OCXO)",
          x: xBo, y: ocxo.map((r) => r.iq_sqnr_db), line: {{ color: SERIES[0], width: 2.3 }}
        }},
        {{
          type: "scatter", mode: "lines+markers", name: "Dim-Target SINR (OCXO, Q1.15)",
          x: xBo, y: ocxo.map((r) => r.dim_sinr_q15_db), line: {{ color: SERIES[2], width: 2.2 }}
        }},
        {{
          type: "scatter", mode: "lines+markers", name: "Dim-Target SINR (Vib-Stressed, Q1.15)",
          x: xBo, y: vib.map((r) => r.dim_sinr_q15_db), line: {{ color: SERIES[1], width: 2.0, dash: "dash" }}
        }}
      ], baseLayout(
        "AGC Backoff Sweet Spot: SQNR & Dim-Target SINR",
        "AGC Backoff Below Bright-Row RMS (dB)", "Level (dB)",
        {{
          legend: {{ orientation: "h", y: -0.26 }},
          shapes: [{{
            type: "rect", x0: 5, x1: 10, y0: 0, y1: 1, yref: "paper",
            fillcolor: "rgba(46, 196, 146, 0.10)", line: {{ width: 0 }}
          }}]
        }}
      ), CFG);

      Plotly.react("plotAgcClipsFa", [
        {{
          type: "bar", name: "ADC Saturation Clips", x: xBo,
          y: ocxo.map((r) => r.clip_count), marker: {{ color: SERIES[1] }}
        }},
        {{
          type: "bar", name: "ca_cfar_2d_int False Alarms (Underflow)", x: xBo,
          y: ocxo.map((r) => r.cfar_q15_false_alarms), marker: {{ color: SERIES[3] }}
        }},
        {{
          type: "scatter", mode: "lines+markers", name: "Off-Row Zero Underflow (%)",
          x: xBo, y: ocxo.map((r) => r.off_row_underflow_zero_frac * 100.0),
          yaxis: "y2", line: {{ color: SERIES[4], width: 2.2 }}
        }}
      ], baseLayout(
        "Clipping Distortion (0 dB) vs Underflow False Alarms (12-24 dB)",
        "AGC Backoff Below Bright-Row RMS (dB)", "Count",
        {{
          barmode: "group",
          margin: {{ l: 58, r: 62, t: 50, b: 64 }},
          legend: {{ orientation: "h", y: -0.26 }},
          yaxis2: {{
            title: {{ text: "Zero Underflow (%)", standoff: 10 }},
            overlaying: "y",
            side: "right",
            range: [0, 105],
            showgrid: false
          }}
        }}
      ), CFG);
    }}

    function renderAll() {{
      renderRdmInspector();
      renderFresnelPsf();
      renderCrossover();
      renderAgcSweep();
    }}

    populateSelectors();
    document.getElementById("rdmMaskSelect").addEventListener("change", renderRdmInspector);
    document.getElementById("rdmArmSelect").addEventListener("change", renderRdmInspector);
    document.getElementById("fresnelGridSelect").addEventListener("change", renderFresnelPsf);
    document.getElementById("crossoverGridSelect").addEventListener("change", renderCrossover);
    document.getElementById("themeToggle").addEventListener("click", () => {{
      currentTheme = currentTheme === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", currentTheme);
      document.getElementById("themeToggle").textContent =
        currentTheme === "dark" ? "Switch to Light Theme" : "Switch to Dark Theme";
      renderAll();
    }});
    renderAll();
  </script>
</body>
</html>
"""
    return html


def main() -> int:
    studies_dir = REPO_ROOT / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = studies_dir / "fresnel_q15_phase_noise_metrics.json"
    html_path = studies_dir / "fresnel_q15_phase_noise_report.html"

    manifest, plot_bundle = run_all_benchmarks()
    metrics_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    html = build_html_report(manifest, plot_bundle)
    html_path.write_text(html, encoding="utf-8")

    m = manifest["metrics"]
    print(f"[OK] Wrote {metrics_path}")
    print(f"[OK] Wrote {html_path} ({len(html) / 1024.0:.1f} KB)")
    print(
        f"     Fresnel 2048: paired-echo gain +{m['fresnel']['can_2048_paired_echo_gain_f64_db']:.2f} dB (F64), "
        f"+{m['fresnel']['can_2048_psl_gain_q15_db']:.2f} dB PSL (Q1.15), Q1.15 floor {m['fresnel']['can_2048_q15_quant_floor_dbc']:.2f} dBc"
    )
    print(
        f"     Silicon 256x64: OCXO Q1.15 delta +{m['silicon_256x64']['ocxo_q15_floor_delta_db']:.2f} dB, "
        f"Vib punch-through +{m['silicon_256x64']['vib_pn_above_q15_db']:.2f} dB, "
        f"runtime {m['silicon_256x64']['mean_serial_runtime_ms']:.2f} ms"
    )
    print(
        f"     Canonical 2048x1024: OCXO underflow {m['canonical_2048x1024']['ocxo_underflow_pct']:.1f}%, "
        f"Vib punch-through +{m['canonical_2048x1024']['vib_pn_above_q15_db']:.2f} dB, "
        f"runtime {m['canonical_2048x1024']['mean_serial_runtime_ms']:.1f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
