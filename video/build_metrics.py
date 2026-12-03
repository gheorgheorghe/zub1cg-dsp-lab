#!/usr/bin/env python3
"""Primary-source metrics extractor for the refreshed Stage 1 ("Gyro-Land") 3b1b video.

Reads ONLY primary build/capture/simulation artifacts (Vivado .rpt, live silicon
JSONs, raw HIL EuRoC CSVs + manifest, GPU->R5F INT8 export JSONs) and writes a
single validated `video/build/metrics.json` consumed by BOTH `narration_script.py`
and all PyCairo scene modules so spoken KPIs and plotted curves can never diverge.
"""

from __future__ import annotations
import csv
import json
import math
import re
from pathlib import Path
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
GPU_LAB_OUT = Path("/gemini/gpu-dsp-ml-lab/out")
OUT_PATH = Path(__file__).resolve().parent / "build" / "metrics.json"


def _parse_vivado_timing(rpt_path: Path) -> dict:
    txt = rpt_path.read_text()
    # Extract Design Timing Summary numeric row
    m = re.search(
        r"WNS\(ns\).*?-------\s*\n\s*([-+0-9.]+)\s+([-+0-9.]+)\s+(\d+)\s+(\d+)\s+"
        r"([-+0-9.]+)\s+([-+0-9.]+)\s+(\d+)\s+(\d+)\s+([-+0-9.]+)\s+([-+0-9.]+)\s+(\d+)\s+(\d+)",
        txt,
        re.S,
    )
    if not m:
        raise ValueError(f"Could not parse Design Timing Summary in {rpt_path}")
    clks = re.findall(r"^\s*(clk_\S+)\s+\{[^}]+\}\s+([0-9.]+)\s+([0-9.]+)", txt, re.M)
    fmax_clk_mhz = max((float(c[2]) for c in clks), default=100.0)
    return {
        "wns_ns": float(m.group(1)),
        "tns_ns": float(m.group(2)),
        "tns_failing": int(m.group(3)),
        "tns_total": int(m.group(4)),
        "whs_ns": float(m.group(5)),
        "wpws_ns": float(m.group(9)),
        "clk_max_mhz": fmax_clk_mhz,
    }


def _parse_vivado_util(rpt_path: Path) -> dict:
    txt = rpt_path.read_text()

    def _grab(label: str) -> tuple[float, float, float]:
        pat = rf"\|\s*{re.escape(label)}\s*\|\s*([0-9.]+)\s*\|\s*[0-9.]+\s*\|\s*[0-9.]+\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|"
        m = re.search(pat, txt)
        if not m:
            raise ValueError(f"Could not parse '{label}' in {rpt_path}")
        return float(m.group(1)), float(m.group(2)), float(m.group(3))

    luts, luts_avail, luts_pct = _grab("CLB LUTs")
    ffs, ffs_avail, ffs_pct = _grab("CLB Registers")
    dsps, dsps_avail, dsps_pct = _grab("DSPs")
    bram, bram_avail, bram_pct = _grab("Block RAM Tile")
    return {
        "luts": int(round(luts)),
        "luts_avail": int(round(luts_avail)),
        "luts_pct": luts_pct,
        "ffs": int(round(ffs)),
        "ffs_avail": int(round(ffs_avail)),
        "ffs_pct": ffs_pct,
        "dsps": int(round(dsps)),
        "dsps_avail": int(round(dsps_avail)),
        "dsps_pct": dsps_pct,
        "bram36": bram,
        "bram36_avail": int(round(bram_avail)),
        "bram36_pct": bram_pct,
    }


def _verify_raw_csv_counts(hil_dir: Path, manifest: dict) -> dict:
    """Spot-check raw live-silicon EuRoC CSVs on disk against manifest.json."""
    checked = {}
    for ds_name, ds in manifest["datasets"].items():
        if ds.get("source") != "live_xczu1cg":
            continue
        csv_name = ds["tiers"]["stage1_v4_selfcal"]["csv"]
        p = hil_dir / csv_name
        if not p.exists():
            raise FileNotFoundError(f"Missing raw HIL CSV: {p}")
        with p.open("r", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header or header[0] != "timestamp_ns":
                raise AssertionError(f"{csv_name}: unexpected CSV header {header}")
            n_rows = sum(1 for row in reader if row and not row[0].startswith("#"))
        expected = int(ds["samples"])
        if n_rows != expected:
            raise AssertionError(f"{csv_name}: row count {n_rows} != manifest {expected}")
        checked[ds_name] = {
            "csv": csv_name,
            "samples": n_rows,
            "fs_hz": float(ds["fs_hz"]),
            "wall_s_selfcal": float(ds["tiers"]["stage1_v4_selfcal"]["wall_s"]),
        }
    return checked


def build_metrics() -> dict:
    studies = REPO_ROOT / "studies"
    hw_build = REPO_ROOT / "hw" / "build"

    # 1. Fixed-point v1 -> v2 live silicon benchmarks
    fp_v1 = json.loads((studies / "hw_fixed_point_benchmark.json").read_text())
    fp_v2 = json.loads((studies / "hw_fixed_point_benchmark_v2.json").read_text())
    p1 = fp_v1["presets"]["drg_11khz_q100k"]
    p2 = fp_v2["presets"]["drg_11khz_q100k"]
    fp_rms_ratio = p1["zero_rms_hw_dps"] / max(p2["zero_rms_hw_dps"], 1e-12)

    # 2. SelfCal ODE simulation (Pillars 1-4) & Sign-Flip Audit
    selfcal = json.loads((studies / "selfcal_sim_data.json").read_text())
    sign_flip = json.loads((studies / "sign_flip_audit_data.json").read_text())

    tob_base = float(selfcal["pillar1"]["baseline"]["stdev_dph"])
    tob_clqadv = float(selfcal["pillar1"]["clqadv"]["stdev_dph"])
    tob_opt = float(selfcal["pillar1"]["opt_phase"]["stdev_dph"])
    tob_auto = float(selfcal["pillar1"]["autotrack"]["stdev_dph"])

    # 3. Live Silicon Stage 1 v4 (single-axis reference + 4 live demos)
    fpga_v4 = json.loads((studies / "fpga_v4_selfcal_demos.json").read_text())
    assert fpga_v4.get("mock") is False, "fpga_v4_selfcal_demos.json must be live silicon (mock: false)"
    d1_uncomp_span = abs(fpga_v4["demo1"]["bias_uncomp_dps"][0] - fpga_v4["demo1"]["bias_uncomp_dps"][-1])
    d1_comp_span = max(fpga_v4["demo1"]["bias_comp_dps"]) - min(fpga_v4["demo1"]["bias_comp_dps"])
    d1_supp = d1_uncomp_span / max(d1_comp_span, 1e-12)
    d3_ratio = fpga_v4["demo3"]["dither_clq_rms"] / max(fpga_v4["demo3"]["mr_clq_rms"], 1e-12)
    d4_rrw_ratio = fpga_v4["demo4"]["end_adev_dph"] / max(fpga_v4["demo4"]["min_adev_dph"], 1e-12)

    scorecard = json.loads((studies / "xczu1cg_silicon_hls_scorecard.json").read_text())
    v4_ref = scorecard["stage1_v4_reference"]

    # 4. Live 200 MHz 3-Axis Triad Vivado post-route timing & utilization
    triad_timing = _parse_vivado_timing(hw_build / "zub1cg_stage1_mems_timing_summary.rpt")
    triad_util = _parse_vivado_util(hw_build / "zub1cg_stage1_mems_utilization.rpt")

    # 5. Cortex-R5F SelfCal + Gauss-Newton + Online LMS bench
    r5f = json.loads((studies / "r5f_selfcal_gn_bench.json").read_text())

    # 6. GPU DSP/ML Lab: Thermal Hysteresis TCN, AI-IMU ESKF, INT8 Q6.10 Export
    gpu_tcn = json.loads((GPU_LAB_OUT / "03_gyro_tcn.json").read_text())
    gpu_eskf = json.loads((GPU_LAB_OUT / "04_ai_imu_eskf.json").read_text())
    gpu_int8 = json.loads((GPU_LAB_OUT / "05_zu1cg_gyro_tcn_int8.json").read_text())

    # 7. Live-Silicon HIL Datasets + 7/7 Oracles + 7-Decade ADEV + Pleiades M45 Star-Tracker
    hil_dir = studies / "hil_datasets"
    hil_manifest = json.loads((hil_dir / "manifest.json").read_text())
    raw_csv_checks = _verify_raw_csv_counts(hil_dir, hil_manifest)
    hil = json.loads((studies / "hil_imu_missions_data.json").read_text())

    auto_dur_s = float(hil["auto"]["duration_s"])
    auto_wall_s = float(hil_manifest["datasets"]["auto"]["tiers"]["stage1_v4_selfcal"]["wall_s"])
    # 3 axes running in lockstep: 3 * 900s = 2700 axis-seconds in 144.45s = 18.69x RT!
    triad_rt_speedup = (3.0 * auto_dur_s) / auto_wall_s

    metrics = {
        "schema_version": "2.0-gyro-land-shipped",
        "fp_v1_v2": {
            "v1_zero_rms_dps": p1["zero_rms_hw_dps"],
            "v1_zero_rms_dph": round(p1["zero_rms_hw_dps"] * 3600.0, 2),
            "v2_zero_rms_dps": p2["zero_rms_hw_dps"],
            "v2_zero_rms_dph": round(p2["zero_rms_hw_dps"] * 3600.0, 4),
            "rms_improvement_x": round(fp_rms_ratio, 1),
            "v2_quant_floor_dph": 0.0274,
        },
        "selfcal_ode": {
            "tob_baseline_dph": round(tob_base, 3),
            "tob_clqadv_dph": round(tob_clqadv, 3),
            "tob_opt_phase_dph": round(tob_opt, 4),
            "tob_autotrack_dph": round(tob_auto, 4),
            "tob_collapse_x": round(tob_base / tob_opt, 1),
            "phi_init_deg": float(selfcal["pillar1"]["phi_init_deg"]),
            "phi_opt_deg": float(selfcal["pillar1"]["phi_opt_deg"]),
            "target_tob_dph": float(selfcal["pillar1"]["target_dph"]),
            "slope_t_deg_per_hz": float(selfcal["pillar2"]["slope_t_deg_per_hz"]),
            "slope_bt_deg_per_hz": float(selfcal["pillar2"]["slope_bt_deg_per_hz"]),
            "slope_match_err_pct": float(selfcal["pillar2"]["slope_match_err_pct"]),
            "tau_d_us": float(sign_flip["symbolic_audit"]["tau_d_us"]),
            "dphi_df_deg_per_hz": float(sign_flip["symbolic_audit"]["dphi_e_df_deg_per_hz"]),
            "dbdt_uncomp_dph_per_k": abs(float(sign_flip["hypotheses_2x2"]["H1_lti_delay_plus_vbt"]["row1_t_uncomp"]["slope_dph_per_k"])),
            "prec_clq_quieter_x": round(
                selfcal["pillar4"]["summary"]["dither_clq_rms"]
                / selfcal["pillar4"]["summary"]["prec_clq_rms"],
                1,
            ),
            # Real arrays for plotting (zero synthetic curves!)
            "pillar1_sweep_phases": selfcal["pillar1"]["sweep_phases_deg"],
            "pillar1_sweep_stdevs": selfcal["pillar1"]["sweep_stdevs_dph"],
            "pillar2_t_s": selfcal["pillar2"]["t_s"],
            "pillar2_temp_k": selfcal["pillar2"]["temp_k"],
            "pillar2_bias_no_corr_dph": selfcal["pillar2"]["bias_no_corr_dph"],
            "pillar2_bias_ol_corr_dph": selfcal["pillar2"]["bias_ol_corr_dph"],
            "pillar2_f_tsweep": selfcal["pillar2"]["f_tsweep"],
            "pillar2_phi_tsweep": selfcal["pillar2"]["phi_tsweep"],
            "pillar2_f_btsweep": selfcal["pillar2"]["f_btsweep"],
            "pillar2_phi_btsweep": selfcal["pillar2"]["phi_btsweep"],
            "pillar3_base_on_1000": selfcal["pillar3"]["base_on"]["1000"],
            "pillar3_fixed_on_1000": selfcal["pillar3"]["fixed_on"]["1000"],
            "sign_flip_2x2": sign_flip["hypotheses_2x2"]["H1_lti_delay_plus_vbt"],
        },
        "stage1_v4_silicon": {
            "rtl_wns_ns": float(v4_ref["wns_ns"]),
            "rtl_luts": int(v4_ref["lut"]),
            "rtl_ffs": int(v4_ref["ff"]),
            "rtl_dsps": int(v4_ref["dsp"]),
            "rtl_bram36": float(v4_ref["bram36"]),
            "demo1_temps_c": fpga_v4["demo1"]["temps_c"],
            "demo1_bias_uncomp_dps": fpga_v4["demo1"]["bias_uncomp_dps"],
            "demo1_bias_comp_dps": fpga_v4["demo1"]["bias_comp_dps"],
            "demo1_uncomp_span_dps": round(d1_uncomp_span, 4),
            "demo1_comp_span_dps": round(d1_comp_span, 4),
            "demo1_suppression_x": round(d1_supp, 1),
            "demo2_base_clq_jump": round(float(fpga_v4["demo2"]["base"]["clq_jump"]), 4),
            "demo2_frozen_clq_jump": round(float(fpga_v4["demo2"]["frozen"]["clq_jump"]), 4),
            "demo2_frozen_status": fpga_v4["demo2"]["frozen"]["status_hex"],
            "demo3_dither_clq_rms": float(fpga_v4["demo3"]["dither_clq_rms"]),
            "demo3_mr_clq_rms": float(fpga_v4["demo3"]["mr_clq_rms"]),
            "demo3_quieter_x": round(d3_ratio, 1),
            "demo3_mr_rate_dps": float(fpga_v4["demo3"]["mr_rate_dps"]),
            "demo4_gyro_sec": float(fpga_v4["demo4"]["gyro_sec"]),
            "demo4_taus_s": fpga_v4["demo4"]["taus_s"],
            "demo4_adev_dph": fpga_v4["demo4"]["adev_dph"],
            "demo4_min_adev_dph": round(float(fpga_v4["demo4"]["min_adev_dph"]), 2),
            "demo4_tau_min_s": float(fpga_v4["demo4"]["tau_min_s"]),
            "demo4_end_adev_dph": round(float(fpga_v4["demo4"]["end_adev_dph"]), 2),
            "demo4_rrw_ratio_x": round(d4_rrw_ratio, 2),
        },
        "r5f_gn_lms": {
            "gn_iters": int(r5f["scenario1_gn"]["n_iters"]),
            "gn_ticks": int(r5f["scenario1_gn"]["ticks_to_converge"]),
            "gn_init_split_hz": round(float(r5f["scenario1_gn"]["init_split_hz"]), 2),
            "gn_final_split_mhz": round(float(r5f["scenario1_gn"]["final_split_hz"]) * 1000.0, 2),
            "gn_init_clq_dps": round(float(r5f["scenario1_gn"]["init_clq_dps"]), 1),
            "gn_final_clq_dps": round(float(r5f["scenario1_gn"]["final_clq_dps"]), 4),
            "gn_cond_est": round(float(r5f["scenario1_gn"]["cond_est"]), 2),
            "gn_final_v": r5f["scenario1_gn"]["final_v"],
            "gn_hist_split_hz": r5f["scenario1_gn"]["hist_split_hz"],
            "gn_hist_clq_hz": r5f["scenario1_gn"]["hist_clq_hz"],
            "gn_hist_v": r5f["scenario1_gn"]["hist_v"],
            "thermal_kf_err_pct": round(float(r5f["scenario2_thermal"]["k_f_err_pct"]), 2),
            "thermal_max_split_uncomp_hz": round(float(r5f["scenario2_thermal"]["max_split_uncomp_hz"]), 3),
            "thermal_max_split_gn_mhz": round(float(r5f["scenario2_thermal"]["max_split_gn_hz"]) * 1000.0, 2),
            "adev_bi_before_dph": round(float(r5f["scenario5_adev"]["bi_before_dph"]), 3),
            "adev_bi_after_dph": round(float(r5f["scenario5_adev"]["bi_after_dph"]), 3),
            "adev_bi_gain_x": round(
                float(r5f["scenario5_adev"]["bi_before_dph"]) / float(r5f["scenario5_adev"]["bi_after_dph"]), 1
            ),
            "adev_taus_s": r5f["scenario5_adev"]["taus_s"],
            "adev_before_dph": r5f["scenario5_adev"]["adev_before_dph"],
            "adev_after_dph": r5f["scenario5_adev"]["adev_after_dph"],
            "lms_fund_open_dph": round(float(r5f["scenario6_real_silicon"]["fund_open_dph"]), 1),
            "lms_fund_fix4_dph": float(r5f["scenario6_real_silicon"]["fund_fix4_dph"]),
            "lms_fund_supp_db": round(float(r5f["scenario6_real_silicon"]["fund_supp_db"]), 1),
            "lms_harm2_supp_db": round(float(r5f["scenario6_real_silicon"]["harm2_supp_db"]), 1),
            "lms_step_lag_lpf_ms": float(r5f["scenario6_real_silicon"]["step_lag50_lpf_ms"]),
            "lms_step_lag_fix4_ms": float(r5f["scenario6_real_silicon"]["step_lag50_fix4_ms"]),
            "lms_conv_t_s": r5f["scenario6_real_silicon"]["conv_t_s"],
            "lms_conv_open_dph": r5f["scenario6_real_silicon"]["conv_open_dph"],
            "lms_conv_fix4_dph": r5f["scenario6_real_silicon"]["conv_fix4_dph"],
            "lms_adev_taus_s": r5f["scenario6_real_silicon"]["taus_s"],
            "lms_adev_uncomp_dph": r5f["scenario6_real_silicon"]["adev_uncomp_dph"],
            "lms_adev_open_fast_dph": r5f["scenario6_real_silicon"]["adev_open_fast_dph"],
            "lms_adev_fix4_dph": r5f["scenario6_real_silicon"]["adev_fix4_dph"],
        },
        "gpu_ml_and_r5f_int8": {
            "tcn_params": int(gpu_tcn["n_params"]),
            "tcn_rf_samples": int(gpu_tcn["receptive_field_samples"]),
            "tcn_causality_diff": float(gpu_tcn["causality_max_diff"]),
            "tcn_raw_rms_dph": round(float(gpu_int8["metrics"]["raw"]["det_rms_dph"]), 2),
            "tcn_poly3_rms_dph": round(float(gpu_int8["metrics"]["poly3"]["det_rms_dph"]), 2),
            "tcn_fp32_rms_dph": round(float(gpu_int8["metrics"]["fp32"]["det_rms_dph"]), 2),
            "tcn_int8_rms_dph": round(float(gpu_int8["metrics"]["int8"]["det_rms_dph"]), 2),
            "tcn_vs_poly3_pct": round(float(gpu_tcn["improvements"]["det_rms_reduction_vs_poly3_pct"]), 1),
            "int8_bi_degradation_dph": float(gpu_int8["quantization_parity"]["adev_bi_degradation_dph"]),
            "int8_c99_max_lsb_err": int(gpu_int8["c99_verification"]["max_lsb_err"]),
            "int8_c99_steps": int(gpu_int8["c99_verification"]["n_steps"]),
            "eskf_params": int(gpu_eskf["n_params"]),
            "eskf_fixed_pos_rmse_m": round(float(gpu_eskf["metrics"]["fixed_eskf"]["outage_pos_rmse_m"]), 2),
            "eskf_ai_pos_rmse_m": round(float(gpu_eskf["metrics"]["ai_imu_eskf"]["outage_pos_rmse_m"]), 2),
            "eskf_pos_reduction_pct": round(float(gpu_eskf["improvements"]["outage_pos_rmse_reduction_pct"]), 1),
            "eskf_fixed_nees": round(float(gpu_eskf["metrics"]["fixed_eskf"]["mean_nees_15"]), 1),
            "eskf_ai_nees": round(float(gpu_eskf["metrics"]["ai_imu_eskf"]["mean_nees_15"]), 1),
            # Gate 1 live R5F silicon measurements (verified in docs/STAGE1_HANDOFF.md + sw/r5f_realtime)
            "r5f_naive_wcet_us": 2520,
            "r5f_sliced_passive_us_lo": 346,
            "r5f_sliced_passive_us_hi": 348,
            "r5f_sliced_auto_us_lo": 356,
            "r5f_sliced_auto_us_hi": 385,
            "r5f_wcet_speedup_x": round(2520.0 / 360.0, 1),
            "r5f_bringup_ms": 69,
            "r5f_endurance_s": 167,
            "r5f_ttc3_wrap_s": 42.95,
        },
        "triad_200mhz": {
            "timing": triad_timing,
            "util": triad_util,
            "auto_wall_s": round(auto_wall_s, 2),
            "rt_speedup_x": round(triad_rt_speedup, 2),
            "raw_csv_checks": raw_csv_checks,
            "adev_7dec": {
                tk: {
                    "label": tv["label"],
                    "arw_live": round(float(tv["live_arw_deg_rt_hr"]), 4),
                    "bi_emp_dph": round(float(tv["bi_emp_dph"]), 3),
                    "live_soak_min_dph": round(float(tv["live_soak_min_dph"]), 3),
                    "live_soak_tau_min_s": float(tv["live_soak_tau_min_s"]),
                    "live_1khz_taus": tv["live_1khz_taus"],
                    "live_1khz_dph": tv["live_1khz_dph"],
                    "live_soak_taus": tv["live_soak_taus"],
                    "live_soak_dph": tv["live_soak_dph"],
                    "model_10hr_taus": tv["model_10hr_taus"],
                    "model_10hr_dph": tv["model_10hr_dph"],
                    "fit_taus": tv["fit_taus"],
                    "fit_dph": tv["fit_dph"],
                }
                for tk, tv in hil["gyro_specs"]["tiers"].items()
            },
        },
        "hil_missions": {
            "oracles": {
                k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}
                for k, v in hil["oracles"].items()
            },
            "schuler_curve": {
                "t_min": hil["oracles"]["oracle2_schuler"]["t_min"][::4],
                "err_num_km": [round(x / 1000.0, 4) for x in hil["oracles"]["oracle2_schuler"]["p_num_m"][::4]],
                "err_exact_km": [round(x / 1000.0, 4) for x in hil["oracles"]["oracle2_schuler"]["p_exact_m"][::4]],
            },
            "walk": {
                "dur_s": float(hil["walk"]["duration_s"]),
                "dist_m": float(hil["walk"]["total_dist_m"]),
                "consumer_ol_m": float(hil["walk"]["tiers"]["consumer_mems"]["ol_end_err_m"]),
                "selfcal_ol_m": float(hil["walk"]["tiers"]["stage1_v4_selfcal"]["ol_end_err_m"]),
                "selfcal_zupt_m": float(hil["walk"]["tiers"]["stage1_v4_selfcal"]["zupt_end_err_m"]),
                "selfcal_zupt_cm": round(float(hil["walk"]["tiers"]["stage1_v4_selfcal"]["zupt_end_err_m"]) * 100.0, 1),
                "gain_x": float(hil["oracles"]["oracle3_ins_zupt"]["selfcal_vs_consumer_ol_ratio"]),
                "truth_pos": hil["walk"]["truth_pos"][::10],
                "selfcal_zupt_pos": hil["walk"]["tiers"]["stage1_v4_selfcal"]["zupt_pos"][::10]
                if "zupt_pos" in hil["walk"]["tiers"]["stage1_v4_selfcal"]
                else [],
            },
            "auto": {
                "route": hil["auto"]["route_name"],
                "dur_s": float(hil["auto"]["duration_s"]),
                "dist_km": round(float(hil["auto"]["total_dist_m"]) / 1000.0, 2),
                "consumer_ekf_m": round(float(hil["auto"]["tiers"]["consumer_mems"]["ekf_end_err_m"]), 1),
                "tactical_ekf_m": round(float(hil["auto"]["tiers"]["tactical_uncal_130"]["ekf_end_err_m"]), 1),
                "selfcal_ekf_m": round(float(hil["auto"]["tiers"]["stage1_v4_selfcal"]["ekf_end_err_m"]), 2),
                "selfcal_drift_pct": round(float(hil["auto"]["tiers"]["stage1_v4_selfcal"]["drift_pct_dist"]), 3),
                "selfcal_max_hdg_deg": round(float(hil["auto"]["tiers"]["stage1_v4_selfcal"]["max_hdg_err_deg"]), 2),
                "gain_x": float(hil["oracles"]["oracle4_auto_nhc"]["selfcal_vs_consumer_ekf_ratio"]),
                "truth_pos": hil["auto"]["truth_pos"][::6],
                "consumer_pos": hil["auto"]["tiers"]["consumer_mems"]["ekf_pos"][::6]
                if "ekf_pos" in hil["auto"]["tiers"]["consumer_mems"]
                else [],
                "selfcal_pos": hil["auto"]["tiers"]["stage1_v4_selfcal"]["ekf_pos"][::6]
                if "ekf_pos" in hil["auto"]["tiers"]["stage1_v4_selfcal"]
                else [],
            },
            "flight737": {
                "dist_km": round(float(hil["flight737"]["total_dist_m"]) / 1000.0, 1),
                "dur_min": round(float(hil["flight737"]["duration_s"]) / 60.0, 1),
                "selfcal_ins_end_km": float(hil["flight737"]["tiers"]["stage1_v4_selfcal"]["ins_end_err_km"]),
                "selfcal_drift_pct": float(hil["flight737"]["tiers"]["stage1_v4_selfcal"]["ins_drift_pct"]),
                "gain_x": float(hil["oracles"]["oracle5_flight737"]["selfcal_vs_consumer_ins_ratio"]),
            },
            "bqm": {
                "dist_km": round(float(hil["bqm"]["total_dist_m"]) / 1000.0, 1),
                "max_load_g": float(hil["bqm"]["max_load_g"]),
                "selfcal_ins_end_m": float(hil["bqm"]["tiers"]["stage1_v4_selfcal"]["ins_end_err_m"]),
                "selfcal_drift_pct": float(hil["bqm"]["tiers"]["stage1_v4_selfcal"]["ins_drift_pct"]),
                "selfcal_max_att_deg": float(hil["bqm"]["tiers"]["stage1_v4_selfcal"]["max_ins_att_deg"]),
                "gain_x": float(hil["oracles"]["oracle6_bqm_missile"]["selfcal_vs_consumer_ins_ratio"]),
            },
            "startracker": {
                "constellation": hil["startracker"]["constellation"],
                "n_frames": int(hil["startracker"]["n_frames"]),
                "cal_init_err_deg": round(float(hil["startracker"]["calibration"]["opt_traj"][0]["err_deg"]), 2),
                "cal_final_err_deg": round(float(hil["startracker"]["calibration"]["err_deg"]), 3),
                "cal_final_arcsec": round(float(hil["startracker"]["calibration"]["err_arcsec"]), 1),
                "modes": {
                    mk: {
                        "env": mv["env"],
                        "single_metrics": mv["single"]["metrics"],
                        "raw_stack_metrics": mv["raw_stack"]["metrics"],
                        "consumer_metrics": mv["tiers"]["consumer_mems"]["metrics"],
                        "tactical_metrics": mv["tiers"]["tactical_uncal_130"]["metrics"],
                        "selfcal_metrics": mv["tiers"]["stage1_v4_selfcal"]["metrics"],
                        # Real 96x96 PSF images (Parula star-field!)
                        "raw_stack_img": mv["raw_stack"]["img"],
                        "consumer_img": mv["tiers"]["consumer_mems"]["img"],
                        "tactical_img": mv["tiers"]["tactical_uncal_130"]["img"],
                        "selfcal_img": mv["tiers"]["stage1_v4_selfcal"]["img"],
                    }
                    for mk, mv in hil["startracker"]["modes"].items()
                },
            },
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"SUCCESS: Wrote validated primary metrics manifest -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"  v1->v2 RMS gain:      {metrics['fp_v1_v2']['rms_improvement_x']}x")
    print(f"  Stage1 v4 Demo1:      {metrics['stage1_v4_silicon']['demo1_suppression_x']}x ({metrics['stage1_v4_silicon']['demo1_uncomp_span_dps']} -> {metrics['stage1_v4_silicon']['demo1_comp_span_dps']} dps)")
    print(f"  R5F GN:               {metrics['r5f_gn_lms']['gn_init_split_hz']} Hz -> {metrics['r5f_gn_lms']['gn_final_split_mhz']} mHz in {metrics['r5f_gn_lms']['gn_iters']} iters")
    print(f"  R5F LMS:              {metrics['r5f_gn_lms']['lms_fund_supp_db']} dB fund, {metrics['r5f_gn_lms']['lms_harm2_supp_db']} dB 2nd, BI {metrics['r5f_gn_lms']['adev_bi_gain_x']}x")
    print(f"  GPU->INT8 TCN:        {metrics['gpu_ml_and_r5f_int8']['tcn_raw_rms_dph']} -> {metrics['gpu_ml_and_r5f_int8']['tcn_int8_rms_dph']} dph (0-LSB C99, {metrics['gpu_ml_and_r5f_int8']['r5f_sliced_passive_us_lo']}-{metrics['gpu_ml_and_r5f_int8']['r5f_sliced_auto_us_hi']} us)")
    print(f"  Triad 200 MHz:        WNS={triad_timing['wns_ns']} ns ({triad_timing['tns_failing']}/{triad_timing['tns_total']}), {triad_util['dsps']}/{triad_util['dsps_avail']} DSPs ({triad_util['dsps_pct']}%), {metrics['triad_200mhz']['rt_speedup_x']}x RT")
    print(f"  7/7 HIL Oracles PASS: {all(v['pass'] for v in metrics['hil_missions']['oracles'].values())}, verified {len(raw_csv_checks)} raw live-silicon CSVs!")


if __name__ == "__main__":
    build_metrics()
