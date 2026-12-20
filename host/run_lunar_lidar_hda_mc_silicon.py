#!/usr/bin/env python3
"""Reproducible 20-shot live-silicon qualification runner for Stage 1 v6 Pillar 2.

Executes the Shackleton Crater Lunar Darkness 3-Beam Coherent Doppler Flash-LiDAR +
Onboard Hazard Detection & Avoidance (HDA) campaign across all 4 regimes using the
paired live ZUBoard 1CG silicon gyro streams, capturing statistical distributions,
serial runtime, peak memory, the analytical DEM HDA map grid, and Shot-0 spot-check
traces into `studies/stage1_v6_lunar_lidar_hda_metrics.json`.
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

from host.lunar_lidar_hda import (  # noqa: E402
    REGIME_CONFIGS,
    LunarLidarHDAParams,
    ShackletonHazardDEM,
    _load_silicon_stream,
    build_lunar_lander_truth,
    compute_hda_map_grid,
    run_lunar_lidar_hda_episode,
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _sanitize(obj: Any) -> Any:
    """Recursively convert numpy types and replace any non-finite floats with None."""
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


def _summarize_failure_modes(shots: list[dict[str, Any]], reg_key: str) -> dict[str, Any]:
    counts: dict[str, int] = {}
    failing_shots: list[dict[str, Any]] = []
    for idx, s in enumerate(shots):
        out = str(s.get("outcome", "UNKNOWN"))
        counts[out] = counts.get(out, 0) + 1
        if not s.get("safe_touchdown", False):
            failing_shots.append(
                {
                    "shot": idx,
                    "outcome": out,
                    "miss_from_divert_m": s.get("miss_from_divert_m"),
                    "miss_from_nominal_m": s.get("miss_from_nominal_m"),
                    "touchdown_slope_deg": s.get("touchdown_slope_deg"),
                    "touchdown_roughness_m": s.get("touchdown_roughness_m"),
                    "impact_speed_mps": s.get("impact_speed_mps"),
                    "impact_tilt_deg": s.get("impact_tilt_deg"),
                    "hazard_strike": s.get("hazard_strike"),
                }
            )
    note_map = {
        "selfcal_dark_lidar_hda": (
            "Primary nominal architecture: active 3-beam Doppler Flash-LiDAR + onboard HDA divert."
        ),
        "selfcal_dark_lidar_no_hda": (
            "Ablation without HDA: precise navigation to nominal (0,0) crater-rim boulder hazard causes strikes."
        ),
        "selfcal_dark_pure_ins": (
            "Pure INS baseline in permanent darkness: zero range/velocity aiding causes rapid drift and crashes."
        ),
        "consumer_mems_dark_lidar": (
            "Consumer MEMS gyro baseline with identical LiDAR+HDA: excessive gyro drift degrades attitude and divert precision."
        ),
    }
    return {
        "outcome_counts": counts,
        "n_failures": len(failing_shots),
        "failure_note": note_map.get(reg_key, ""),
        "worst_failures": sorted(
            failing_shots,
            key=lambda x: float(x.get("miss_from_divert_m") or 0.0),
            reverse=True,
        )[:5],
    }


def _build_spot_check_trace(ep: dict[str, Any], max_pts: int = 400) -> dict[str, Any]:
    traj = ep["trajectory"]
    n = len(traj["t_s"])
    if n > max_pts:
        idx = np.linspace(0, n - 1, max_pts, dtype=int)
    else:
        idx = np.arange(n, dtype=int)

    pos_err = [
        round(
            math.sqrt(
                (float(traj["x_m"][i]) - float(traj["est_x_m"][i])) ** 2
                + (float(traj["y_m"][i]) - float(traj["est_y_m"][i])) ** 2
                + (float(traj["z_m"][i]) - float(traj["est_z_m"][i])) ** 2
            ),
            3,
        )
        for i in idx
    ]
    return {
        "t": [traj["t_s"][i] for i in idx],
        "x": [traj["x_m"][i] for i in idx],
        "y": [traj["y_m"][i] for i in idx],
        "z": [traj["z_m"][i] for i in idx],
        "est_x": [traj["est_x_m"][i] for i in idx],
        "est_y": [traj["est_y_m"][i] for i in idx],
        "est_z": [traj["est_z_m"][i] for i in idx],
        "agl": [traj["agl_m"][i] for i in idx],
        "pos_err_m": pos_err,
        "vel_err_mps": [traj["vel_err_mps"][i] for i in idx],
        "att_err_deg": [traj["att_err_deg"][i] for i in idx],
        "tilt_deg": [traj["tilt_deg"][i] for i in idx],
        "tvc_deg": [traj["tvc_deg"][i] for i in idx],
        "n_valid_beams": [int(traj["active_beams"][i]) for i in idx],
        "divert_xy": ep["divert_pad_xy_m"],
        "td_xy": [ep["dx_nom_m"], ep["dy_nom_m"]],
        "td_slope_deg": ep["touchdown_slope_deg"],
        "td_roughness_m": ep["touchdown_roughness_m"],
        "hazard_strike": bool(ep["hazard_strike"]),
        "safe_touchdown": bool(ep["safe_touchdown"]),
        "hda_triggered": bool(ep["hda_triggered"]),
        "hda_trigger_t_s": ep["hda_trigger_t_s"],
        "impact_speed_mps": ep["impact_speed_mps"],
        "impact_tilt_deg": ep["impact_tilt_deg"],
        "outcome": ep["outcome"],
    }


def _compact_hda_map(raw_map: dict[str, Any], dem: ShackletonHazardDEM, prm: LunarLidarHDAParams) -> dict[str, Any]:
    """Attach canonical keys expected by viz-cockpit alongside original keys."""
    def _round2d(mat: list[list[float]], nd: int = 3) -> list[list[float]]:
        return [[round(float(v), nd) for v in row] for row in mat]

    nom_haz = bool(
        dem.is_hazard(
            0.0,
            0.0,
            max_slope_deg=prm.hazard_slope_deg,
            max_roughness_m=prm.hazard_roughness_m,
            footpad_radius_m=prm.footpad_radius_m,
        )
    )
    return {
        "x_m": [round(float(v), 2) for v in raw_map["x_m"]],
        "y_m": [round(float(v), 2) for v in raw_map["y_m"]],
        "z_m": _round2d(raw_map["z_m"], 3),
        "slope_deg": _round2d(raw_map["slope_deg"], 3),
        "roughness_m": _round2d(raw_map["roughness_m"], 4),
        "safe_mask": raw_map["safe_mask"],
        "cost": _round2d(raw_map["cost_map"], 3),
        "selected_xy": [round(float(v), 2) for v in raw_map["best_xy_m"]],
        "best_slope_deg": round(float(raw_map["best_slope_deg"]), 3),
        "best_roughness_m": round(float(raw_map["best_roughness_m"]), 4),
        "best_dist_m": round(float(raw_map["best_dist_m"]), 2),
        "nominal_slope_deg": round(float(raw_map["nominal_slope_deg"]), 3),
        "nominal_roughness_m": round(float(raw_map["nominal_roughness_m"]), 4),
        "nominal_hazard": nom_haz,
        "safe_area_pct": round(float(raw_map["safe_area_pct"]), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--silicon-npz",
        type=Path,
        default=Path("/tmp/stage1_v5_booster_silicon_20shot.npz"),
    )
    parser.add_argument("--n-shots", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=20260601)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "studies" / "stage1_v6_lunar_lidar_hda_metrics.json",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()

    npz_raw = np.load(args.silicon_npz, allow_pickle=False)
    silicon_meta = json.loads(str(npz_raw["meta_json"].item())) if "meta_json" in npz_raw else {}
    npz_raw.close()

    prm = LunarLidarHDAParams()
    truth = build_lunar_lander_truth(duration_s=240.0, fs_hz=10.0)
    dem = ShackletonHazardDEM(pad_pos=truth["pos_w"][-1])
    n_steps = len(truth["t"])

    regimes_out: dict[str, Any] = {}
    total_steps = 0

    for r_idx, (reg, cfg) in enumerate(REGIME_CONFIGS.items()):
        t_reg0 = time.perf_counter()
        streams, _ = _load_silicon_stream(
            args.silicon_npz, cfg["npz_key"], n_steps, n_shots=args.n_shots
        )
        shots: list[dict[str, Any]] = []
        sample_trace: dict[str, Any] | None = None
        reg_steps = 0

        for s_idx in range(streams.shape[0]):
            ep = run_lunar_lidar_hda_episode(
                regime=reg,
                gyro_res_dps=streams[s_idx],
                seed=args.seed_base + r_idx * 1000 + s_idx * 37,
                params=prm,
                truth=truth,
                dem=dem,
                record_history=(s_idx == 0),
            )
            reg_steps += int(ep["steps_run"])
            total_steps += int(ep["steps_run"])
            if s_idx == 0:
                sample_trace = _build_spot_check_trace(ep)
                ep.pop("trajectory", None)
                ep.pop("hda_scan", None)
            ep["shot"] = s_idx
            shots.append(ep)

        reg_wall_s = time.perf_counter() - t_reg0
        miss_div = np.array([s["miss_from_divert_m"] for s in shots], dtype=np.float64)
        miss_nom = np.array([s["miss_from_nominal_m"] for s in shots], dtype=np.float64)
        spds = np.array([s["impact_speed_mps"] for s in shots], dtype=np.float64)
        tilts = np.array([s["impact_tilt_deg"] for s in shots], dtype=np.float64)
        slopes = np.array([s["touchdown_slope_deg"] for s in shots], dtype=np.float64)
        roughs = np.array([s["touchdown_roughness_m"] for s in shots], dtype=np.float64)
        atts = np.array([s["peak_att_err_deg"] for s in shots], dtype=np.float64)
        drops = np.array([s["beam_dropout_pct"] for s in shots], dtype=np.float64)
        rejs = np.array([s["mahalanobis_rejects"] for s in shots], dtype=np.float64)
        n_ok = int(sum(1 for s in shots if s["safe_touchdown"]))
        n_haz = int(sum(1 for s in shots if s["hazard_strike"]))
        n_run = len(shots)

        regimes_out[reg] = {
            "label": cfg["label"],
            "tier_key": cfg["tier_key"],
            "lidar_enabled": bool(cfg["lidar_enabled"]),
            "hda_enabled": bool(cfg["hda_enabled"]),
            "n_shots": n_run,
            "safe_count": n_ok,
            "safe_rate_pct": round(100.0 * n_ok / max(n_run, 1), 2),
            "hazard_strike_count": n_haz,
            "cep50_m": round(float(np.median(miss_div)), 2),
            "mean_miss_m": round(float(np.mean(miss_div)), 2),
            "p95_miss_m": round(float(np.percentile(miss_div, 95)), 2),
            "max_miss_m": round(float(np.max(miss_div)), 2),
            "cep50_nominal_m": round(float(np.median(miss_nom)), 2),
            "mean_impact_speed_mps": round(float(np.mean(spds)), 2),
            "mean_impact_tilt_deg": round(float(np.mean(tilts)), 2),
            "mean_touchdown_slope_deg": round(float(np.mean(slopes)), 2),
            "mean_touchdown_roughness_m": round(float(np.mean(roughs)), 3),
            "mean_peak_att_err_deg": round(float(np.mean(atts)), 3),
            "mean_beam_dropout_pct": round(float(np.mean(drops)), 2),
            "mean_mahalanobis_rejects": round(float(np.mean(rejs)), 2),
            "wall_time_s": round(reg_wall_s, 3),
            "ms_per_step": round(1000.0 * reg_wall_s / max(reg_steps, 1), 4),
            "failure_modes": _summarize_failure_modes(shots, reg),
            "shots": shots,
            "sample_trace": sample_trace,
        }
        print(
            f"[P2 {reg}] safe={n_ok}/{n_run} ({100.0*n_ok/n_run:.1f}%), "
            f"haz={n_haz}, CEP50={np.median(miss_div):.2f} m, "
            f"p95={np.percentile(miss_div, 95):.2f} m, max={np.max(miss_div):.2f} m | "
            f"{reg_wall_s:.2f}s ({1000.0*reg_wall_s/max(reg_steps,1):.3f} ms/step)",
            flush=True,
        )

    hda_map_raw = compute_hda_map_grid(
        dem,
        grid_half_m=prm.hda_grid_half_m,
        grid_step_m=prm.hda_grid_step_m,
        max_slope_deg=prm.hda_max_slope_deg,
        max_roughness_m=prm.hda_max_roughness_m,
        divert_cost_per_m=prm.hda_divert_cost_per_m,
    )
    hda_map = _compact_hda_map(hda_map_raw, dem, prm)

    wall_s = time.perf_counter() - t0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Isolated 1-shot tracemalloc probe after timed sweep so runtime is uncontaminated
    tracemalloc.start()
    _probe_streams, _ = _load_silicon_stream(
        args.silicon_npz, REGIME_CONFIGS["selfcal_dark_lidar_hda"]["npz_key"], n_steps, n_shots=1
    )
    run_lunar_lidar_hda_episode(
        regime="selfcal_dark_lidar_hda",
        gyro_res_dps=_probe_streams[0],
        seed=args.seed_base,
        params=prm,
        truth=truth,
        dem=dem,
        record_history=True,
    )
    _, peak_tm_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    nom = regimes_out["selfcal_dark_lidar_hda"]
    no_hda = regimes_out["selfcal_dark_lidar_no_hda"]
    pure_ins = regimes_out["selfcal_dark_pure_ins"]
    mems = regimes_out["consumer_mems_dark_lidar"]

    manifest: dict[str, Any] = {
        "pillar": "pillar2_lunar_lidar_hda",
        "provenance": "measured_silicon_hybrid",
        "git_sha": _git_sha(),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "command": " ".join(sys.argv),
        "silicon_dataset_path": str(args.silicon_npz),
        "silicon_meta": silicon_meta,
        "n_shots": int(args.n_shots),
        "seed_base": int(args.seed_base),
        "anchor_lat_deg": prm.shackleton_lat_deg,
        "anchor_lon_deg": prm.shackleton_lon_deg,
        "g_lunar_mps2": prm.g_lunar_mps2,
        "total_steps": int(total_steps),
        "wall_time_s": round(wall_s, 3),
        "ms_per_step": round(1000.0 * wall_s / max(total_steps, 1), 4),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "peak_tracemalloc_mb": round(peak_tm_bytes / (1024.0 * 1024.0), 2),
        "complexity": (
            "O(N_steps * (N_beams * N_coarse + D_eskf^2)) per episode; "
            "HDA flash scan O(N_grid^2) once at trigger AGL (~400 rays)"
        ),
        "baseline_deltas": {
            "hda_vs_no_hda_safe_rate_pp": round(nom["safe_rate_pct"] - no_hda["safe_rate_pct"], 2),
            "hda_vs_no_hda_hazard_delta": nom["hazard_strike_count"] - no_hda["hazard_strike_count"],
            "hda_vs_pure_ins_safe_rate_pp": round(nom["safe_rate_pct"] - pure_ins["safe_rate_pct"], 2),
            "hda_vs_pure_ins_cep50_ratio": round(
                pure_ins["cep50_m"] / max(nom["cep50_m"], 1e-6), 2
            ),
            "selfcal_vs_mems_safe_rate_pp": round(nom["safe_rate_pct"] - mems["safe_rate_pct"], 2),
            "selfcal_vs_mems_cep50_ratio": round(mems["cep50_m"] / max(nom["cep50_m"], 1e-6), 2),
        },
        "hda_map_truth": hda_map,
        "regimes": regimes_out,
    }

    clean = _sanitize(manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clean, indent=None, separators=(",", ":"), allow_nan=False))
    size_kb = args.out.stat().st_size / 1024.0
    print(
        f"[P2 DONE] wrote {args.out} ({size_kb:.1f} KB) | "
        f"wall={wall_s:.2f}s, rss={peak_rss_mb:.1f} MB, tm={peak_tm_bytes/(1024*1024):.1f} MB"
    )


if __name__ == "__main__":
    main()
