#!/usr/bin/env python3
"""Reproducible 20-shot live-silicon qualification runner for Stage 1 v6 Pillar 3.

Executes the 4-Gyro Regular Tetrahedral Skewed-Redundant FDI Booster RTLS campaign
using the paired live ZUBoard 1CG silicon gyro streams, capturing statistical
distributions, serial runtime, peak memory, tetrad geometry invariants, Shot-0 full
traces, and zoomed 10 Hz fault-injection windows into
`studies/stage1_v6_tetrad_fdi_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.gnc_closed_loop import (  # noqa: E402
    BOOSTER_BLACKOUT_END_NOM_S,
    BOOSTER_BLACKOUT_START_S,
    BOOSTER_RADALT_LOCK_M,
    AeroGridfinTVCPlant,
    InnovationClampedNavFilter,
    booster_vib_grms_at,
    build_booster_rtls_aero_truth,
)
from host.tetrad_fdi import (  # noqa: E402
    DEFAULT_REGIME_SPECS,
    DEG2RAD,
    TetradFDIEngine,
    TetradGeometry,
    _apply_axis_fault,
    _get_effective_tier_cfg,
    build_tetrad_noise_stream,
    load_silicon_npz,
    run_tetrad_fdi_episode,
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def _capture_shot0_detailed_trace(
    truth: dict[str, Any],
    gyro_noise_dps: np.ndarray,
    spec: dict[str, Any],
    geom: TetradGeometry,
) -> dict[str, Any]:
    """Replay Shot 0 bit-identically to capture 3D (x,y,z), pos_err_m, and zoomed 10 Hz fault window."""
    use_tetrad = bool(spec["use_tetrad"])
    use_fdi = bool(spec["use_fdi"])
    tier_key = str(spec["tier_key"])
    vre_dph_g2 = float(spec["vre_dph_g2"])
    sigma_g_dps = float(spec["sigma_g_dps"])
    fault_type = str(spec["fault_type"])
    fault_axis = 0
    fault_dps = float(spec["fault_dps"])
    fault_time_s = float(spec["fault_time_s"])
    seed = int(spec["seed_base"])

    eff_tier = _get_effective_tier_cfg(tier_key)
    ab = np.array(eff_tier["accel_bias_mps2"], dtype=np.float64)
    an = float(eff_tier["accel_noise_mps2"])

    t_arr = truth["t"]
    dt = 1.0 / float(truth["fs_hz"])
    t_end = float(t_arr[-1])
    n_steps = min(len(t_arr), gyro_noise_dps.shape[0])

    noise_4_dps = gyro_noise_dps if use_tetrad else None
    noise_3_dps = None if use_tetrad else np.asarray(gyro_noise_dps[:, :3], dtype=np.float64)
    fdi = TetradFDIEngine(geometry=geom, sigma_g_dps=sigma_g_dps) if (use_tetrad and use_fdi) else None

    rng = np.random.default_rng(seed)
    plant = AeroGridfinTVCPlant(truth, k0=0)
    nav = InnovationClampedNavFilter(
        truth["pos_w"][0],
        truth["vel_w"][0],
        truth["R_wb"][0],
        tier_key,
    )
    ab_shot = ab * rng.uniform(0.7, 1.3, size=3)
    vre_sign = rng.choice([-1.0, 1.0], size=3)

    p_hat = nav.p.copy()
    v_hat = nav.v.copy()
    R_hat = nav.R.copy()
    w_hat = plant.w.copy()

    t_detect: float | None = None
    t_isolate: float | None = None
    t_fault_actual: float | None = None
    isolated_axis_final: int | None = None
    detect_step_idx: int | None = None
    isolate_step_idx: int | None = None
    fault_step_idx: int | None = None

    full: dict[str, list[Any]] = {
        "t": [],
        "x": [],
        "y": [],
        "z": [],
        "alt_m": [],
        "pos_err_m": [],
        "miss_m": [],
        "tilt_deg": [],
        "att_err_deg": [],
        "parity_z": [],
        "glrt_stat": [],
        "cusum_stat": [],
        "isolated_axis": [],
        "mode": [],
        "gdop": [],
    }
    zoom: dict[str, list[Any]] = {
        "t": [],
        "parity_z": [],
        "glrt_stat": [],
        "cusum_stat": [],
        "isolated_axis": [],
        "mode": [],
        "gdop": [],
        "att_err_deg": [],
        "pos_err_m": [],
    }

    z_lo = fault_time_s - 1.0
    z_hi = fault_time_s + 2.0

    for k in range(n_steps):
        tk = float(t_arr[k])
        w_prev = plant.w.copy()
        plant.step(
            dt,
            truth["pos_w"][k],
            truth["vel_w"][k],
            truth["acc_w"][k],
            truth["R_wb"][k],
            truth["w_b"][k],
            p_hat,
            v_hat,
            R_hat,
            w_hat,
            tk,
            t_end,
        )
        g_vib = booster_vib_grms_at(tk)
        vre_dps = vre_sign * (vre_dph_g2 * (g_vib**2) / 3600.0)
        w_imu = 0.5 * (w_prev + plant.w)
        w_true_plus_vre = w_imu + vre_dps * DEG2RAD
        vib_a_std = an + 0.015 * g_vib
        f_meas = plant.f_b + ab_shot + rng.normal(0.0, vib_a_std, size=3)

        fault_active = (fault_type != "none") and (tk >= fault_time_s)
        if fault_active and fault_step_idx is None:
            fault_step_idx = k
            t_fault_actual = round(tk, 3)

        if use_tetrad and noise_4_dps is not None:
            y_4 = geom.project(w_true_plus_vre) + noise_4_dps[k] * DEG2RAD
            if fault_active:
                y_4 = _apply_axis_fault(y_4, fault_axis % 4, fault_type, fault_dps)
            if fdi is not None:
                st = fdi.step(y_4, f_meas, dt)
                w_meas = st.omega_hat_rad_s
                if fault_active and st.fault_detected and detect_step_idx is None:
                    detect_step_idx = k
                    t_detect = round(tk, 3)
                if fault_active and st.fault_isolated and isolate_step_idx is None:
                    isolate_step_idx = k
                    t_isolate = round(tk, 3)
                    isolated_axis_final = st.isolated_axis
            else:
                w_meas = geom.reconstruct_full(y_4)
                st = None
        else:
            assert noise_3_dps is not None
            w_meas = w_true_plus_vre + noise_3_dps[k] * DEG2RAD
            if fault_active:
                w_meas = _apply_axis_fault(w_meas, fault_axis % 3, fault_type, fault_dps)
            st = None

        gnss_ok = (tk < BOOSTER_BLACKOUT_START_S) or (tk > BOOSTER_BLACKOUT_END_NOM_S)
        gnss_pos = (plant.p + rng.normal(0.0, 0.8, size=3)) if gnss_ok else None
        agl_true = plant.p[2] - plant.pad_z
        if agl_true < BOOSTER_RADALT_LOCK_M:
            radalt_m = float(plant.p[2] + rng.normal(0.0, 2.0))
            raddop_vz = float(plant.v[2] + rng.normal(0.0, 0.7))
        else:
            radalt_m = None
            raddop_vz = None

        ns = nav.step(
            dt,
            w_meas,
            f_meas,
            eff_tier,
            gnss_pos,
            radalt_m,
            raddop_vz,
            use_innovation_clamp=True,
        )
        p_hat = ns["p"]
        v_hat = ns["v"]
        R_hat = ns["R"]
        w_hat = ns["w_corr"]
        pos_err = float(np.linalg.norm(plant.p - p_hat))

        pz_val = float(st.parity_z if st is not None else 0.0)
        glrt_val = float(st.glrt_stat if st is not None else 0.0)
        cusum_val = float(st.cusum_stat if st is not None else 0.0)
        mode_val = st.mode if st is not None else "TRIAD_3GYRO"
        iso_val = None if st is None else st.isolated_axis
        gdop_val = float(st.gdop_active if st is not None else math.sqrt(3.0))

        if k % 10 == 0 or fault_step_idx == k or detect_step_idx == k or isolate_step_idx == k or plant.terminated:
            full["t"].append(round(tk, 2))
            full["x"].append(round(float(plant.p[0] - plant.pad_pos[0]), 2))
            full["y"].append(round(float(plant.p[1] - plant.pad_pos[1]), 2))
            full["z"].append(round(float(plant.p[2] - plant.pad_pos[2]), 2))
            full["alt_m"].append(round(max(0.0, plant.agl_m), 2))
            full["pos_err_m"].append(round(pos_err, 3))
            full["miss_m"].append(round(float(plant.pad_miss_m), 3))
            full["tilt_deg"].append(round(float(plant.tilt_true_deg), 3))
            full["att_err_deg"].append(round(float(plant.est_att_err_deg), 3))
            full["parity_z"].append(round(pz_val, 3))
            full["glrt_stat"].append(round(glrt_val, 3))
            full["cusum_stat"].append(round(cusum_val, 3))
            full["isolated_axis"].append(iso_val)
            full["mode"].append(mode_val)
            full["gdop"].append(round(gdop_val, 4))

        if z_lo <= tk <= z_hi:
            zoom["t"].append(round(tk, 2))
            zoom["parity_z"].append(round(pz_val, 3))
            zoom["glrt_stat"].append(round(glrt_val, 3))
            zoom["cusum_stat"].append(round(cusum_val, 3))
            zoom["isolated_axis"].append(iso_val)
            zoom["mode"].append(mode_val)
            zoom["gdop"].append(round(gdop_val, 4))
            zoom["att_err_deg"].append(round(float(plant.est_att_err_deg), 3))
            zoom["pos_err_m"].append(round(pos_err, 3))

        if plant.terminated:
            break

    td_xy = [
        round(float(plant.p[0] - plant.pad_pos[0]), 3),
        round(float(plant.p[1] - plant.pad_pos[1]), 3),
    ]
    full["t_fault"] = t_fault_actual
    full["t_detect"] = t_detect
    full["t_isolate"] = t_isolate
    full["fault_axis"] = fault_axis
    full["isolated_axis_final"] = isolated_axis_final
    full["td_xy"] = td_xy
    full["outcome"] = str(plant.outcome)
    full["zoom_window"] = zoom
    return full


def _summarize_failure_modes(shots: list[dict[str, Any]], reg_key: str) -> dict[str, Any]:
    counts: dict[str, int] = {}
    failing_shots: list[dict[str, Any]] = []
    for s in shots:
        out = str(s.get("outcome", "UNKNOWN"))
        counts[out] = counts.get(out, 0) + 1
        if not s.get("safe", False):
            failing_shots.append(
                {
                    "shot": s.get("run"),
                    "outcome": out,
                    "miss_m": s.get("miss_m"),
                    "impact_speed_mps": s.get("impact_speed_mps"),
                    "impact_tilt_deg": s.get("impact_tilt_deg"),
                    "fault_axis": s.get("fault_axis"),
                    "isolation_correct": s.get("isolation_correct"),
                    "detect_steps": s.get("detect_steps"),
                    "isolate_steps": s.get("isolate_steps"),
                }
            )
    note_map = {
        "tetrad_fdi_hardover": (
            "Nominal 4-gyro skewed tetrad + GLRT/CUSUM FDI under +40 dps hardover fault during ascent."
        ),
        "tetrad_fdi_stuck_zero": (
            "Subtle 0 dps stuck-zero fault during GNSS blackout (t=102 s) where angular rate drops to zero."
        ),
        "triad_no_fdi_hardover": (
            "Strongest non-redundant 3-axis triad baseline under identical +40 dps hardover: unobservable fault causes total loss of control."
        ),
        "tetrad_consumer_mems_hardover": (
            "Consumer MEMS 4-gyro tetrad + FDI baseline: higher white noise / VRE degrades isolation speed, false alarms, or landing precision."
        ),
    }
    return {
        "outcome_counts": counts,
        "n_failures": len(failing_shots),
        "failure_note": note_map.get(reg_key, ""),
        "worst_failures": sorted(
            failing_shots, key=lambda x: float(x.get("miss_m") or 0.0), reverse=True
        )[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--silicon-npz",
        type=Path,
        default=Path("/tmp/stage1_v5_booster_silicon_20shot.npz"),
    )
    parser.add_argument("--n-shots", type=int, default=20)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "studies" / "stage1_v6_tetrad_fdi_metrics.json",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()

    npz_raw = np.load(args.silicon_npz, allow_pickle=False)
    silicon_meta = json.loads(str(npz_raw["meta_json"].item())) if "meta_json" in npz_raw else {}
    npz_raw.close()

    truth = build_booster_rtls_aero_truth(duration_s=300.0, fs_hz=10.0)
    n_truth_steps = len(truth["t"])
    silicon = load_silicon_npz(args.silicon_npz, n_runs=args.n_shots)
    geom = TetradGeometry()

    regimes_out: dict[str, Any] = {}
    total_steps = 0

    for spec in DEFAULT_REGIME_SPECS:
        t_reg0 = time.perf_counter()
        rkey = str(spec["key"])
        use_tetrad = bool(spec["use_tetrad"])
        use_fdi = bool(spec["use_fdi"])
        base_noise = silicon[str(spec["npz_key"])]
        noise_stream = build_tetrad_noise_stream(base_noise) if use_tetrad else base_noise

        shots: list[dict[str, Any]] = []
        reg_steps = 0
        for r in range(args.n_shots):
            ax = r % (4 if use_tetrad else 3)
            ep = run_tetrad_fdi_episode(
                truth=truth,
                gyro_noise_dps=noise_stream[r],
                tier_key=str(spec["tier_key"]),
                vre_dph_g2=float(spec["vre_dph_g2"]),
                sigma_g_dps=float(spec["sigma_g_dps"]),
                use_tetrad=use_tetrad,
                use_fdi=use_fdi,
                fault_type=str(spec["fault_type"]),
                fault_axis=ax,
                fault_dps=float(spec["fault_dps"]),
                fault_time_s=float(spec["fault_time_s"]),
                seed=int(spec["seed_base"]) + r * 37,
                capture_trace=False,
            )
            ep["run"] = r
            shots.append(ep)
            # Estimate episode steps (3001 max, bounded by outcome)
            reg_steps += n_truth_steps
            total_steps += n_truth_steps

        reg_wall_s = time.perf_counter() - t_reg0
        sample_trace = _capture_shot0_detailed_trace(truth, noise_stream[0], spec, geom)

        misses = np.array([s["miss_m"] for s in shots], dtype=np.float64)
        tilts = np.array([s["impact_tilt_deg"] for s in shots], dtype=np.float64)
        spds = np.array([s["impact_speed_mps"] for s in shots], dtype=np.float64)
        props = np.array([s["prop_rem_kg"] for s in shots], dtype=np.float64)
        atts = np.array([s["peak_att_err_deg"] for s in shots], dtype=np.float64)
        succ = int(sum(1 for s in shots if s["safe"]))
        iso_ok = int(sum(1 for s in shots if s["isolation_correct"]))
        det_steps = [int(s["detect_steps"]) for s in shots if s["detect_steps"] is not None]
        iso_steps = [int(s["isolate_steps"]) for s in shots if s["isolate_steps"] is not None]
        fa_total = int(sum(int(s["false_alarms"]) for s in shots))
        n_run = len(shots)

        regimes_out[rkey] = {
            "label": str(spec["label"]),
            "n_shots": n_run,
            "safe_count": succ,
            "safe_rate_pct": round(100.0 * succ / max(n_run, 1), 2),
            "cep50_m": round(float(np.median(misses)), 3),
            "mean_miss_m": round(float(np.mean(misses)), 3),
            "p95_miss_m": round(float(np.percentile(misses, 95)), 3),
            "max_miss_m": round(float(np.max(misses)), 3),
            "mean_impact_speed_mps": round(float(np.mean(spds)), 3),
            "mean_impact_tilt_deg": round(float(np.mean(tilts)), 3),
            "mean_prop_rem_kg": round(float(np.mean(props)), 2),
            "mean_peak_att_err_deg": round(float(np.mean(atts)), 3),
            "isolation_correct_count": iso_ok,
            "isolation_pct": (
                round(100.0 * iso_ok / max(n_run, 1), 2) if (use_tetrad and use_fdi) else None
            ),
            "max_detect_steps": max(det_steps) if det_steps else None,
            "max_isolate_steps": max(iso_steps) if iso_steps else None,
            "mean_detect_steps": round(float(np.mean(det_steps)), 2) if det_steps else None,
            "mean_isolate_steps": round(float(np.mean(iso_steps)), 2) if iso_steps else None,
            "false_alarms_total": fa_total,
            "wall_time_s": round(reg_wall_s, 3),
            "ms_per_step": round(1000.0 * reg_wall_s / max(reg_steps, 1), 4),
            "failure_modes": _summarize_failure_modes(shots, rkey),
            "shots": shots,
            "sample_trace": sample_trace,
        }
        print(
            f"[P3 {rkey}] safe={succ}/{n_run} ({100.0*succ/n_run:.1f}%), "
            f"iso={iso_ok}/{n_run}, max_det={max(det_steps) if det_steps else None}, "
            f"max_iso={max(iso_steps) if iso_steps else None}, FA={fa_total}, "
            f"CEP50={np.median(misses):.2f} m, p95={np.percentile(misses, 95):.2f} m | "
            f"{reg_wall_s:.2f}s",
            flush=True,
        )

    # Exact nullspace dimension via rank of H (4x3)
    nullspace_dim = int(4 - np.linalg.matrix_rank(geom.H))

    wall_s = time.perf_counter() - t0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Isolated 1-shot tracemalloc probe after timed sweep so runtime is uncontaminated
    tracemalloc.start()
    _p_spec = DEFAULT_REGIME_SPECS[0]
    _p_noise = build_tetrad_noise_stream(silicon[str(_p_spec["npz_key"])])
    run_tetrad_fdi_episode(
        truth=truth,
        gyro_noise_dps=_p_noise[0],
        tier_key=str(_p_spec["tier_key"]),
        vre_dph_g2=float(_p_spec["vre_dph_g2"]),
        sigma_g_dps=float(_p_spec["sigma_g_dps"]),
        use_tetrad=True,
        use_fdi=True,
        fault_type=str(_p_spec["fault_type"]),
        fault_axis=0,
        fault_dps=float(_p_spec["fault_dps"]),
        fault_time_s=float(_p_spec["fault_time_s"]),
        seed=int(_p_spec["seed_base"]),
        capture_trace=True,
    )
    _, peak_tm_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    nom = regimes_out["tetrad_fdi_hardover"]
    triad = regimes_out["triad_no_fdi_hardover"]
    mems = regimes_out["tetrad_consumer_mems_hardover"]

    manifest: dict[str, Any] = {
        "pillar": "pillar3_tetrad_fdi",
        "provenance": "measured_silicon_hybrid",
        "git_sha": _git_sha(),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "command": " ".join(sys.argv),
        "silicon_dataset_path": str(args.silicon_npz),
        "silicon_meta": silicon_meta,
        "n_shots": int(args.n_shots),
        "seed_base": int(DEFAULT_REGIME_SPECS[0]["seed_base"]),
        "total_steps": int(total_steps),
        "wall_time_s": round(wall_s, 3),
        "ms_per_step": round(1000.0 * wall_s / max(total_steps, 1), 4),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "peak_tracemalloc_mb": round(peak_tm_bytes / (1024.0 * 1024.0), 2),
        "complexity": "O(N_steps * (4*3 + D_eskf^2)) per episode; FDI parity+GLRT+CUSUM is O(1) per sample",
        "geometry": {
            "H": geom.H.tolist(),
            "parity_vec": geom.parity_vec.tolist(),
            "gdop_full": float(geom.gdop_full),
            "gdop_sub": round(float(geom.gdop_sub), 6),
            "sub_cond": float(geom.sub_cond),
            "nullspace_dim": nullspace_dim,
            "sub_max_noise_gain": round(float(geom.sub_max_noise_gain), 6),
        },
        "baseline_deltas": {
            "tetrad_vs_triad_safe_rate_pp": round(nom["safe_rate_pct"] - triad["safe_rate_pct"], 2),
            "tetrad_vs_triad_cep50_ratio": round(triad["cep50_m"] / max(nom["cep50_m"], 1e-6), 2),
            "selfcal_vs_mems_safe_rate_pp": round(nom["safe_rate_pct"] - mems["safe_rate_pct"], 2),
            "selfcal_vs_mems_cep50_ratio": round(mems["cep50_m"] / max(nom["cep50_m"], 1e-6), 2),
        },
        "regimes": regimes_out,
    }

    clean = _sanitize(manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clean, indent=None, separators=(",", ":"), allow_nan=False))
    size_kb = args.out.stat().st_size / 1024.0
    print(
        f"[P3 DONE] wrote {args.out} ({size_kb:.1f} KB) | "
        f"wall={wall_s:.2f}s, rss={peak_rss_mb:.1f} MB, tm={peak_tm_bytes/(1024*1024):.1f} MB"
    )


if __name__ == "__main__":
    main()
