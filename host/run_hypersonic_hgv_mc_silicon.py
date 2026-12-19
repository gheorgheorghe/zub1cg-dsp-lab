#!/usr/bin/env python3
"""Reproducible 20-shot live-silicon qualification runner for Stage 1 v6 Pillar 4.

Executes the Mach 8.66 Hypersonic Glide Vehicle (HGV) Re-Entry, Plasma Blackout,
Two-Node TPS-to-IMU Thermal Soak, Bit-Exact PL INT8 TCN Hysteresis Cancellation &
Edwards AFB Runway 22L TAEM Energy-Corridor campaign across all 4 regimes using the
paired live ZUBoard 1CG silicon gyro streams, writing
`studies/stage1_v6_hypersonic_hgv_metrics.json`.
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

from host.hypersonic_hgv import (  # noqa: E402
    DEG2RAD,
    EDWARDS_ALT_M,
    EDWARDS_LAT_DEG,
    EDWARDS_LON_DEG,
    HYPERSONIC_REGIMES,
    R_EARTH_M,
    RAD2DEG,
    HypersonicHGVParams,
    PLInt8TCNCanceller,
    ThermalSoakNode,
    _prepare_gyro_stream,
    _wrap_angle_pi,
    compute_equilibrium_glide_range_m,
    geodetic_destination,
    geodetic_dist_bearing_m,
    gravity_at_alt,
    lifting_body_cd_of_mach,
    lifting_body_ld_of_mach,
    run_hypersonic_hgv_episode,
    sutton_graves_heat_flux_w_cm2,
    us_std_atm_1976,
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


def _compute_shot0_pos_err_series(
    gyro_res_dps: np.ndarray, regime: str, p: HypersonicHGVParams, seed: int
) -> tuple[np.ndarray, int]:
    """Mirror run_hypersonic_hgv_episode state propagation to record true-vs-est pos_err_m."""
    rng = np.random.default_rng(seed)
    dt = p.dt_s
    max_steps = int(round(p.max_time_s / dt)) + 1
    gyro_stream = _prepare_gyro_stream(gyro_res_dps, max_steps)

    use_tcn = regime == "selfcal_tcn_on"
    hyst_sensor_mult = {
        "selfcal_tcn_on": 1.0,
        "selfcal_tcn_off": 1.0,
        "tactical_uncal_hgv": 1.25,
        "consumer_mems_hgv": 2.0,
    }[regime]

    lat_t, lon_t = geodetic_destination(
        EDWARDS_LAT_DEG,
        EDWARDS_LON_DEG,
        p.initial_approach_brg_deg * DEG2RAD,
        p.initial_range_to_edwards_m,
    )
    h_t = p.h0_m
    v_t = p.v0_mps
    gam_t = p.gamma0_deg * DEG2RAD
    _, brg_to_edw0 = geodetic_dist_bearing_m(lat_t, lon_t, EDWARDS_LAT_DEG, EDWARDS_LON_DEG)
    psi_t = _wrap_angle_pi(brg_to_edw0 + p.initial_heading_err_deg * DEG2RAD)
    bank_t = 0.0

    lat_hat, lon_hat, h_hat, v_hat, gam_hat, psi_hat = lat_t, lon_t, h_t, v_t, gam_t, psi_t
    att_err_rad = np.zeros(3, dtype=np.float64)

    soak = ThermalSoakNode()
    tcn = PLInt8TCNCanceller()
    hyst_st = 0.0
    prev_dT_hyst = 0.0
    hyst_true_dph = 0.0
    hyst_comp_dph = 0.0
    tcn_steps_per_update = max(1, int(round(p.tcn_dt_s / dt)))

    s_turn_sign = 1.0
    bank_cmd_prev = 0.0
    bank_max_rad = p.bank_max_deg * DEG2RAD
    bank_rate_max_rad = p.bank_rate_max_dps * DEG2RAD
    axis_gain = np.array(p.hyst_axis_gain, dtype=np.float64)
    taem_lat = EDWARDS_LAT_DEG
    taem_lon = EDWARDS_LON_DEG

    pos_err_log: list[float] = []
    t = 0.0
    for k in range(max_steps):
        rho, t_amb_k, a_snd = us_std_atm_1976(h_t)
        mach = v_t / max(a_snd, 200.0)
        q_bar = 0.5 * rho * v_t * v_t
        q_dot = sutton_graves_heat_flux_w_cm2(rho, v_t, p.nose_radius_m)
        g = gravity_at_alt(h_t)
        ld = lifting_body_ld_of_mach(mach, p.ld_hyp, p.ld_sub)
        cd = lifting_body_cd_of_mach(mach, p.cd_hyp, p.cd_sub)
        cl = cd * ld
        d_m = q_bar * cd / p.wing_loading_kg_m2
        l_m = q_bar * cl / p.wing_loading_kg_m2
        plasma_bo = (mach > p.blackout_mach_min) and (q_dot > p.blackout_qdot_min_w_cm2)

        _, t_imu_c = soak.step(q_dot, t_amb_k, dt)
        dT_imu_c = t_imu_c - 25.0

        if k % tcn_steps_per_update == 0:
            dT_step = dT_imu_c - prev_dT_hyst
            prev_dT_hyst = dT_imu_c
            hyst_st = 0.94 * hyst_st + 0.06 * dT_imu_c + 0.15 * dT_step
            hyst_true_dph = 3.8 * hyst_st * hyst_sensor_mult
            if use_tcn:
                hyst_comp_dph = tcn.step(dT_imu_c) * p.tcn_residual_trim_bias_scale
            else:
                tcn.step(dT_imu_c)
                hyst_comp_dph = 0.0

        hyst_err_dps = (hyst_true_dph - hyst_comp_dph) / 3600.0
        omega_err_dps = gyro_stream[k] + axis_gain * hyst_err_dps
        att_err_rad += (omega_err_dps * DEG2RAD) * dt
        gam_hat = gam_t + att_err_rad[1]
        psi_hat = _wrap_angle_pi(psi_t + att_err_rad[2])

        if (not plasma_bo) and (t >= p.gnss_min_time_s):
            lat_hat += p.gnss_pos_gain * (lat_t - lat_hat)
            lon_hat += p.gnss_pos_gain * (lon_t - lon_hat)
            h_hat += p.gnss_pos_gain * (h_t - h_hat)
            v_hat += p.gnss_vel_gain * (v_t - v_hat)
            att_err_rad[2] *= 1.0 - dt / 55.0
            att_err_rad[1] *= 1.0 - dt / 90.0
        else:
            a_noise = rng.normal(0.0, p.accel_noise_mps2, size=2)
            d_m_hat = d_m + a_noise[0]
            v_hat = max(50.0, v_hat + (-d_m_hat - g * math.sin(gam_hat)) * dt)
            gam_hat_clamped = max(math.radians(-45.0), min(math.radians(25.0), gam_hat))
            h_hat = max(0.0, h_hat + v_hat * math.sin(gam_hat_clamped) * dt)
            ds_hat = v_hat * math.cos(gam_hat_clamped) * (R_EARTH_M / (R_EARTH_M + h_hat)) * dt
            lat_hat, lon_hat = geodetic_destination(lat_hat, lon_hat, psi_hat, ds_hat)

        horiz_err, _ = geodetic_dist_bearing_m(lat_hat, lon_hat, lat_t, lon_t)
        pos_err_log.append(math.hypot(horiz_err, h_hat - h_t))

        rng_to_gate_true, _ = geodetic_dist_bearing_m(lat_t, lon_t, taem_lat, taem_lon)
        if k > 20 and (
            (rng_to_gate_true <= p.taem_gate_radius_m and h_t <= 12_500.0)
            or h_t <= p.taem_alt_m
            or v_t <= 155.0
        ):
            break

        rng_to_go_hat, brg_hat = geodetic_dist_bearing_m(lat_hat, lon_hat, taem_lat, taem_lon)
        hdg_err_hat = _wrap_angle_pi(brg_hat - psi_hat)
        rho_h, _, a_h = us_std_atm_1976(h_hat)
        mach_hat = v_hat / max(a_h, 200.0)
        ld_h = lifting_body_ld_of_mach(mach_hat, p.ld_hyp, p.ld_sub)
        cd_h = lifting_body_cd_of_mach(mach_hat, p.cd_hyp, p.cd_sub)
        l_m_hat = 0.5 * rho_h * v_hat * v_hat * (cd_h * ld_h) / p.wing_loading_kg_m2
        g_h = gravity_at_alt(h_hat)
        r_cap_hat = compute_equilibrium_glide_range_m(
            h_hat, v_hat, h_taem_m=p.taem_alt_m, v_taem_mps=180.0, ld_hyp=p.ld_hyp, ld_sub=p.ld_sub
        )
        v_eq_needed = (g_h - v_hat * v_hat / (R_EARTH_M + h_hat)) * math.cos(gam_hat) - 2.6 * v_hat * gam_hat
        if l_m_hat > 0.2:
            bank_eq_mag = math.acos(max(math.cos(bank_max_rad), min(1.0, v_eq_needed / l_m_hat)))
        else:
            bank_eq_mag = 0.0
        energy_ratio = r_cap_hat / max(rng_to_go_hat, 1000.0)
        bank_mag_energy = max(0.0, min(bank_max_rad, math.radians(52.0) * (energy_ratio - 0.92)))
        bank_mag = max(bank_eq_mag, bank_mag_energy) if mach_hat > 3.2 else bank_mag_energy
        bank_mag = min(bank_max_rad, bank_mag)

        if rng_to_go_hat > 120_000.0:
            deadband_rad = math.radians(10.0)
            if hdg_err_hat > deadband_rad:
                s_turn_sign = 1.0
            elif hdg_err_hat < -deadband_rad:
                s_turn_sign = -1.0
            bank_cmd = s_turn_sign * bank_mag
        else:
            k_hdg = 3.2 if rng_to_go_hat > 25_000.0 else 5.5
            turn_bank = max(-bank_max_rad, min(bank_max_rad, k_hdg * hdg_err_hat))
            if (
                abs(hdg_err_hat) < math.radians(6.0)
                and rng_to_go_hat > 12_000.0
                and (h_hat - p.taem_alt_m) > 0.14 * rng_to_go_hat
            ):
                if abs(hdg_err_hat) > math.radians(3.5):
                    s_turn_sign = 1.0 if hdg_err_hat > 0.0 else -1.0
                bank_cmd = s_turn_sign * min(bank_max_rad, math.radians(52.0))
            else:
                bank_cmd = turn_bank

        d_bank_cmd = max(-bank_rate_max_rad * dt, min(bank_rate_max_rad * dt, bank_cmd - bank_cmd_prev))
        bank_cmd_prev += d_bank_cmd
        bank_t_target = max(-math.radians(80.0), min(math.radians(80.0), bank_cmd_prev - att_err_rad[0]))
        d_bank_t = max(-bank_rate_max_rad * dt, min(bank_rate_max_rad * dt, bank_t_target - bank_t))
        bank_t += d_bank_t

        dv_dt = -d_m - g * math.sin(gam_t)
        dgam_dt = (
            l_m * math.cos(bank_t) - (g - v_t * v_t / (R_EARTH_M + h_t)) * math.cos(gam_t)
        ) / max(v_t, 1.0)
        dpsi_dt = (
            l_m * math.sin(bank_t) / max(v_t * math.cos(gam_t), 1.0)
            + (v_t / (R_EARTH_M + h_t)) * math.cos(gam_t) * math.sin(psi_t) * math.tan(lat_t * DEG2RAD)
        )
        dh_dt = v_t * math.sin(gam_t)
        ds_true = v_t * math.cos(gam_t) * (R_EARTH_M / (R_EARTH_M + h_t)) * dt

        v_t = max(120.0, v_t + dv_dt * dt)
        gam_t = max(math.radians(-45.0), min(math.radians(20.0), gam_t + dgam_dt * dt))
        psi_t = _wrap_angle_pi(psi_t + dpsi_dt * dt)
        h_t = max(EDWARDS_ALT_M, h_t + dh_dt * dt)
        lat_t, lon_t = geodetic_destination(lat_t, lon_t, psi_t, ds_true)
        t += dt

    return np.array(pos_err_log, dtype=np.float64), len(pos_err_log)


def _select_footprints(raw_fps: list[dict[str, Any]], target_count: int = 8) -> list[dict[str, Any]]:
    if not raw_fps:
        return []
    n = len(raw_fps)
    if n <= target_count:
        idxs = list(range(n))
    else:
        idxs = sorted({int(round(i * (n - 1) / (target_count - 1))) for i in range(target_count)})
    out: list[dict[str, Any]] = []
    for i in idxs:
        fp = raw_fps[i]
        out.append(
            {
                "t": round(float(fp["t_s"]), 2),
                "alt_km": round(float(fp["alt_km"]), 2),
                "mach": round(float(fp["mach"]), 2),
                "area_km2": round(float(fp["area_km2"]), 1),
                "downrange_km": round(float(fp["downrange_km"]), 1),
                "crossrange_km": round(float(fp["crossrange_km"]), 1),
                "center_lat": round(float(fp["center_lat"]), 5),
                "center_lon": round(float(fp["center_lon"]), 5),
                "edwards_inside": bool(fp["edwards_inside"]),
                "poly_lats": [round(float(v), 5) for v in fp["lats"]],
                "poly_lons": [round(float(v), 5) for v in fp["lons"]],
            }
        )
    return out


def _downsample_trace(
    ep: dict[str, Any], pos_err_arr: np.ndarray, max_pts: int = 360
) -> dict[str, Any]:
    n = len(ep["t"])
    idx = np.linspace(0, n - 1, max_pts, dtype=int) if n > max_pts else np.arange(n, dtype=int)
    pos_len = len(pos_err_arr)
    tcn_raw_dps = ep["hyst_true_dph"] / 3600.0
    tcn_resid_dps = (ep["hyst_true_dph"] - ep["hyst_comp_dph"]) / 3600.0
    return {
        "t": [round(float(ep["t"][i]), 2) for i in idx],
        "lat": [round(float(ep["lat"][i]), 5) for i in idx],
        "lon": [round(float(ep["lon"][i]), 5) for i in idx],
        "alt_m": [round(float(ep["alt"][i]), 1) for i in idx],
        "mach": [round(float(ep["mach"][i]), 3) for i in idx],
        "v_mps": [round(float(ep["speed"][i]), 2) for i in idx],
        "q_dot_w_cm2": [round(float(ep["q_dot_w_cm2"][i]), 2) for i in idx],
        "T_tps_c": [round(float(ep["T_tps_c"][i]), 2) for i in idx],
        "T_imu_c": [round(float(ep["T_imu_c"][i]), 2) for i in idx],
        "plasma_blackout": [int(ep["plasma_blackout"][i]) for i in idx],
        "tcn_raw_bias_dps": [round(float(tcn_raw_dps[i]), 6) for i in idx],
        "tcn_resid_bias_dps": [round(float(tcn_resid_dps[i]), 6) for i in idx],
        "hyst_true_dph": [round(float(ep["hyst_true_dph"][i]), 3) for i in idx],
        "hyst_comp_dph": [round(float(ep["hyst_comp_dph"][i]), 3) for i in idx],
        "pos_err_m": [round(float(pos_err_arr[min(i, pos_len - 1)]), 1) for i in idx],
        "att_err_deg": [round(float(ep["att_err_deg"][i]), 3) for i in idx],
        "bank_deg": [round(float(ep["bank_deg"][i]), 2) for i in idx],
        "ld_ratio": [round(float(ep["ld_ratio"][i]), 3) for i in idx],
        "taem_miss_m": ep["taem_miss_m"],
        "taem_gate_captured": bool(ep["taem_gate_captured"]),
        "final_alt_m": ep["final_alt_m"],
        "final_att_err_deg": ep["final_att_err_deg"],
        "blackout_start_s": ep["blackout_start_s"],
        "blackout_end_s": ep["blackout_end_s"],
        "plasma_blackout_s": ep["plasma_blackout_s"],
        "tcn_cancellation_pct": ep["tcn_cancellation_pct"],
    }


def _summarize_failure_modes(shots: list[dict[str, Any]], reg_key: str) -> dict[str, Any]:
    failing = [s for s in shots if not s.get("taem_gate_captured", False)]
    note_map = {
        "selfcal_tcn_on": (
            "Nominal SelfCal + bit-exact PL INT8 TCN thermal hysteresis cancellation during Mach 8.66 plasma blackout."
        ),
        "selfcal_tcn_off": (
            "Ablation with TCN disabled: uncompensated TPS-to-IMU thermal hysteresis induces roll/attitude drift during blackout."
        ),
        "tactical_uncal_hgv": (
            "Uncalibrated tactical gyro baseline: higher thermal hysteresis & drift degrade TAEM gate precision."
        ),
        "consumer_mems_hgv": (
            "Consumer MEMS baseline: severe drift during >300 s plasma blackout prevents reliable TAEM gate capture."
        ),
    }
    return {
        "n_failures": len(failing),
        "failure_note": note_map.get(reg_key, ""),
        "worst_failures": sorted(
            [
                {
                    "shot": s.get("shot"),
                    "taem_miss_m": s.get("taem_miss_m"),
                    "final_alt_m": s.get("final_alt_m"),
                    "final_att_err_deg": s.get("final_att_err_deg"),
                    "blackout_exit_pos_err_m": s.get("blackout_exit_pos_err_m"),
                    "tcn_cancellation_pct": s.get("tcn_cancellation_pct"),
                }
                for s in failing
            ],
            key=lambda x: float(x.get("taem_miss_m") or 0.0),
            reverse=True,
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
    parser.add_argument("--seed-base", type=int, default=4000)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "studies" / "stage1_v6_hypersonic_hgv_metrics.json",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()

    npz_raw = np.load(args.silicon_npz, allow_pickle=False)
    silicon_meta = json.loads(str(npz_raw["meta_json"].item())) if "meta_json" in npz_raw else {}
    regime_to_key = {
        "selfcal_tcn_on": "selfcal_dps",
        "selfcal_tcn_off": "selfcal_dps",
        "tactical_uncal_hgv": "tactical_uncal_dps",
        "consumer_mems_hgv": "consumer_mems_dps",
    }
    gyro_data = {k: np.asarray(npz_raw[k], dtype=np.float64) for k in set(regime_to_key.values())}
    npz_raw.close()

    prm = HypersonicHGVParams()
    regimes_out: dict[str, Any] = {}
    footprint_polygons: list[dict[str, Any]] = []
    total_steps = 0

    for reg in HYPERSONIC_REGIMES:
        t_reg0 = time.perf_counter()
        arr = gyro_data[regime_to_key[reg]]
        n_run = min(int(args.n_shots), int(arr.shape[0]))
        shots: list[dict[str, Any]] = []
        sample_trace: dict[str, Any] | None = None
        reg_steps = 0

        for s in range(n_run):
            ep = run_hypersonic_hgv_episode(
                arr[s],
                regime=reg,
                params=prm,
                seed=args.seed_base + s,
                record_traces=(s == 0),
            )
            ep_steps = int(round(float(ep["t_end_s"]) / prm.dt_s))
            reg_steps += ep_steps
            total_steps += ep_steps
            if s == 0:
                pos_err_arr, _ = _compute_shot0_pos_err_series(
                    arr[0], reg, prm, seed=args.seed_base
                )
                sample_trace = _downsample_trace(ep, pos_err_arr, max_pts=360)
                if reg == "selfcal_tcn_on":
                    footprint_polygons = _select_footprints(
                        ep.get("footprint_snapshots", []), target_count=8
                    )
                for k in (
                    "t",
                    "lat",
                    "lon",
                    "alt",
                    "speed",
                    "mach",
                    "q_dot_w_cm2",
                    "plasma_blackout",
                    "T_tps_c",
                    "T_imu_c",
                    "hyst_true_dph",
                    "hyst_comp_dph",
                    "bank_deg",
                    "att_err_deg",
                    "heading_rad",
                    "gamma_rad",
                    "ld_ratio",
                    "footprint_snapshots",
                ):
                    ep.pop(k, None)
            ep["shot"] = s
            shots.append(ep)

        reg_wall_s = time.perf_counter() - t_reg0
        m_arr = np.array([s["taem_miss_m"] for s in shots], dtype=np.float64)
        n_ok = int(sum(1 for s in shots if s["taem_gate_captured"]))
        bo_durs = np.array([s["plasma_blackout_s"] for s in shots], dtype=np.float64)
        peak_qs = np.array([s["peak_qdot_w_cm2"] for s in shots], dtype=np.float64)
        t_imus = np.array([s["T_imu_final_c"] for s in shots], dtype=np.float64)
        t_tps_pk = np.array([s["T_tps_peak_c"] for s in shots], dtype=np.float64)
        cancels = np.array([s["tcn_cancellation_pct"] for s in shots], dtype=np.float64)
        att_peaks = np.array([s["peak_att_err_deg"] for s in shots], dtype=np.float64)
        att_finals = np.array([s["final_att_err_deg"] for s in shots], dtype=np.float64)
        bo_exit_pos = np.array([s["blackout_exit_pos_err_m"] for s in shots], dtype=np.float64)

        regimes_out[reg] = {
            "n_shots": n_run,
            "safe_count": n_ok,
            "safe_rate_pct": round(100.0 * n_ok / max(n_run, 1), 2),
            "capture_count": n_ok,
            "capture_pct": round(100.0 * n_ok / max(n_run, 1), 2),
            "cep50_m": round(float(np.median(m_arr)), 2),
            "mean_miss_m": round(float(np.mean(m_arr)), 2),
            "p95_miss_m": round(float(np.percentile(m_arr, 95)), 2),
            "max_miss_m": round(float(np.max(m_arr)), 2),
            "mean_plasma_blackout_s": round(float(np.mean(bo_durs)), 2),
            "min_plasma_blackout_s": round(float(np.min(bo_durs)), 2),
            "mean_peak_qdot_w_cm2": round(float(np.mean(peak_qs)), 2),
            "mean_T_tps_peak_c": round(float(np.mean(t_tps_pk)), 2),
            "mean_T_imu_final_c": round(float(np.mean(t_imus)), 2),
            "mean_tcn_cancellation_pct": round(float(np.mean(cancels)), 2),
            "mean_peak_att_err_deg": round(float(np.mean(att_peaks)), 3),
            "mean_final_att_err_deg": round(float(np.mean(att_finals)), 3),
            "mean_bo_exit_pos_err_m": round(float(np.mean(bo_exit_pos)), 1),
            "wall_time_s": round(reg_wall_s, 3),
            "ms_per_step": round(1000.0 * reg_wall_s / max(reg_steps, 1), 4),
            "failure_modes": _summarize_failure_modes(shots, reg),
            "shots": shots,
            "sample_trace": sample_trace,
        }
        print(
            f"[P4 {reg}] capture={n_ok}/{n_run} ({100.0*n_ok/n_run:.1f}%), "
            f"CEP50={np.median(m_arr):.2f} m, p95={np.percentile(m_arr, 95):.2f} m, "
            f"max={np.max(m_arr):.2f} m, TCN_cancel={np.mean(cancels):.2f}%, "
            f"BO={np.mean(bo_durs):.1f}s | {reg_wall_s:.2f}s",
            flush=True,
        )

    wall_s = time.perf_counter() - t0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Isolated 1-shot tracemalloc probe after timed sweep so runtime is uncontaminated
    tracemalloc.start()
    run_hypersonic_hgv_episode(
        gyro_data["selfcal_dps"][0],
        regime="selfcal_tcn_on",
        params=prm,
        seed=args.seed_base,
        record_traces=True,
    )
    _, peak_tm_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    on = regimes_out["selfcal_tcn_on"]
    off = regimes_out["selfcal_tcn_off"]
    tac = regimes_out["tactical_uncal_hgv"]
    mems = regimes_out["consumer_mems_hgv"]

    manifest: dict[str, Any] = {
        "pillar": "pillar4_hypersonic_hgv",
        "provenance": "measured_silicon_hybrid",
        "git_sha": _git_sha(),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "command": " ".join(sys.argv),
        "silicon_dataset_path": str(args.silicon_npz),
        "silicon_meta": silicon_meta,
        "n_shots": int(args.n_shots),
        "seed_base": int(args.seed_base),
        "target_anchor": {
            "name": "Edwards AFB Runway 22L",
            "lat_deg": EDWARDS_LAT_DEG,
            "lon_deg": EDWARDS_LON_DEG,
            "alt_m": EDWARDS_ALT_M,
        },
        "total_steps": int(total_steps),
        "wall_time_s": round(wall_s, 3),
        "ms_per_step": round(1000.0 * wall_s / max(total_steps, 1), 4),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "peak_tracemalloc_mb": round(peak_tm_bytes / (1024.0 * 1024.0), 2),
        "complexity": (
            "O(N_steps) 3-DOF spherical-Earth integration + O(N_tcn * C^2 * K) "
            "sparse INT8 PL TCN updates every 10 s"
        ),
        "baseline_deltas": {
            "tcn_on_vs_off_safe_rate_pp": round(on["safe_rate_pct"] - off["safe_rate_pct"], 2),
            "tcn_on_vs_off_cep50_ratio": round(off["cep50_m"] / max(on["cep50_m"], 1e-6), 2),
            "tcn_on_vs_tactical_cep50_ratio": round(tac["cep50_m"] / max(on["cep50_m"], 1e-6), 2),
            "tcn_on_vs_mems_cep50_ratio": round(mems["cep50_m"] / max(on["cep50_m"], 1e-6), 2),
            "tcn_on_vs_off_bo_exit_pos_err_ratio": round(
                off["mean_bo_exit_pos_err_m"] / max(on["mean_bo_exit_pos_err_m"], 1e-6), 2
            ),
        },
        "reachable_footprints": footprint_polygons,
        "regimes": regimes_out,
    }

    clean = _sanitize(manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clean, indent=None, separators=(",", ":"), allow_nan=False))
    size_kb = args.out.stat().st_size / 1024.0
    print(
        f"[P4 DONE] wrote {args.out} ({size_kb:.1f} KB) | "
        f"wall={wall_s:.2f}s, rss={peak_rss_mb:.1f} MB, tm={peak_tm_bytes/(1024*1024):.1f} MB"
    )


if __name__ == "__main__":
    main()
