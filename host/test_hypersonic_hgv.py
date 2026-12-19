"""Unit & Physics Verification Tests for Pillar 4 Hypersonic Lifting-Body Re-Entry."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from host.hypersonic_hgv import (
    EDWARDS_ALT_M,
    EDWARDS_LAT_DEG,
    EDWARDS_LON_DEG,
    PLInt8TCNCanceller,
    ThermalSoakNode,
    build_hypersonic_hgv_truth,
    compute_reachable_footprint_polygon,
    lifting_body_ld_of_mach,
    load_pl_tcn_int8_weights,
    point_in_geodetic_polygon,
    run_hypersonic_hgv_episode,
    sutton_graves_heat_flux_w_cm2,
    us_std_atm_1976,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _independent_shoelace_km2(lats: list[float], lons: list[float]) -> float:
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    r_earth = 6_371_000.0
    cos_lat = math.cos(math.radians(float(np.mean(lat_arr))))
    x = (lon_arr - lon_arr[0]) * math.pi / 180.0 * r_earth * cos_lat / 1000.0
    y = (lat_arr - lat_arr[0]) * math.pi / 180.0 * r_earth / 1000.0
    return 0.5 * abs(float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))


def test_us_std_atm_1976_textbook_values() -> None:
    """Verify 1976 US Standard Atmosphere density, temp, and sound speed (< 3% error)."""
    # (alt_m, rho_kg_m3, T_K, a_m_s) — standard COESA 1976 reference table
    refs = [
        (0.0, 1.2250, 288.15, 340.29),
        (11_000.0, 0.3639, 216.65, 295.07),
        (20_000.0, 0.08803, 216.65, 295.07),
        (32_000.0, 0.01322, 228.65, 303.13),
        (50_000.0, 0.001027, 270.65, 329.80),
        (72_000.0, 6.08e-5, 214.65, 293.70),
    ]
    for alt_m, rho_ref, t_ref, a_ref in refs:
        rho, t_k, a = us_std_atm_1976(alt_m)
        assert abs(rho - rho_ref) / rho_ref < 0.03, f"alt={alt_m}: rho={rho} vs {rho_ref}"
        assert abs(t_k - t_ref) / t_ref < 0.03, f"alt={alt_m}: T={t_k} vs {t_ref}"
        assert abs(a - a_ref) / a_ref < 0.03, f"alt={alt_m}: a={a} vs {a_ref}"


def test_sutton_graves_dimensional_accuracy() -> None:
    """Independent SI check of Sutton-Graves convective heating conversion to W/cm^2."""
    rho = 1.966e-3  # ~45 km density [kg/m^3]
    vel = 2450.0    # ~Mach 8 [m/s]
    rn = 0.25       # [m]
    expected_w_cm2 = 1.7415e-4 * math.sqrt(rho / rn) * (vel ** 3) / 1.0e4
    got = sutton_graves_heat_flux_w_cm2(rho, vel, rn)
    assert abs(got - expected_w_cm2) < 1e-9
    # Verify sharp-nose HGV heating exceeds 80 W/cm^2 at peak corridor
    assert sutton_graves_heat_flux_w_cm2(1.0e-2, 2400.0, 0.08) > 80.0


def test_pl_tcn_int8_bit_exact_rtl_vectors() -> None:
    """Production RTL weights parsed from mems_tcn_hyst_int8.sv match golden vectors to 0 LSB."""
    q = load_pl_tcn_int8_weights()
    assert q["w1"].shape == (8, 2, 3)
    assert q["bh"].shape == (1,)
    vec = json.loads((REPO_ROOT / "sim" / "pl_tcn_int8_vectors.json").read_text())
    tcn = PLInt8TCNCanceller(q)
    got = np.array([tcn.step_q8(x) for x in vec["dT_cycle_q8"]], dtype=np.int32)
    exp = np.array(vec["expected_mdph"], dtype=np.int32)
    assert np.array_equal(got, exp), f"max_err={int(np.max(np.abs(got - exp)))} mdph"


def test_mach_scheduled_ld_monotonic() -> None:
    """Lifting-body L/D transitions smoothly from ~2.65 hypersonic to ~4.10 subsonic."""
    ld_sub = lifting_body_ld_of_mach(0.6)
    ld_mid = lifting_body_ld_of_mach(2.5)
    ld_hyp = lifting_body_ld_of_mach(8.2)
    assert ld_sub > ld_mid > ld_hyp
    assert 3.8 <= ld_sub <= 4.3
    assert 2.4 <= ld_hyp <= 2.9


def test_thermal_soak_ode_smooth_heating() -> None:
    """2-node TPS-to-IMU ODE heats smoothly and monotonically under sustained aerothermal flux."""
    soak = ThermalSoakNode()
    assert abs(soak.t_imu_c - 25.0) < 1e-6
    temps = []
    for _ in range(1600):  # 400 s @ 0.25 s
        t_tps, t_imu = soak.step(85.0, 230.0, 0.25)
        assert t_tps > t_imu
        temps.append(t_imu)
    assert all(temps[i + 1] >= temps[i] for i in range(len(temps) - 1))
    assert 60.0 < temps[-1] < 130.0


def test_reachable_footprint_polygon_monotonic_and_edwards() -> None:
    """Footprint area strictly decreases with energy and matches independent Shoelace area."""
    fp_hi = compute_reachable_footprint_polygon(
        39.5, -112.0, 72_000.0, 2_540.0, math.radians(224.0)
    )
    fp_mid = compute_reachable_footprint_polygon(
        37.2, -115.0, 32_000.0, 1_500.0, math.radians(224.0)
    )
    fp_lo = compute_reachable_footprint_polygon(
        35.3, -117.4, 12_000.0, 420.0, math.radians(224.0)
    )
    assert fp_hi["area_km2"] > fp_mid["area_km2"] > fp_lo["area_km2"] > 0.0
    # Polygon is closed
    assert abs(fp_hi["lats"][0] - fp_hi["lats"][-1]) < 1e-9
    assert abs(fp_hi["lons"][0] - fp_hi["lons"][-1]) < 1e-9
    # Independent Shoelace area agreement (< 1%)
    indep_area = _independent_shoelace_km2(fp_hi["lats"], fp_hi["lons"])
    assert abs(indep_area - fp_hi["area_km2"]) / fp_hi["area_km2"] < 0.01
    # Edwards AFB lies strictly inside the initial reachable footprint
    assert point_in_geodetic_polygon(EDWARDS_LAT_DEG, EDWARDS_LON_DEG, fp_hi["lats"], fp_hi["lons"])


def test_closed_loop_four_regime_smoke_and_physics() -> None:
    """Deterministic closed-loop smoke check verifying all Pillar 4 physical invariants."""
    rng = np.random.default_rng(2026)
    n_steps = 3801
    res_selfcal = rng.normal(0.0, 0.008, size=(n_steps, 3))
    res_tactical = rng.normal(0.008, 0.055, size=(n_steps, 3))
    res_consumer = rng.normal(0.08, 0.55, size=(n_steps, 3))

    ep_on = run_hypersonic_hgv_episode(res_selfcal, regime="selfcal_tcn_on", seed=10)
    ep_off = run_hypersonic_hgv_episode(res_selfcal, regime="selfcal_tcn_off", seed=10)
    ep_tac = run_hypersonic_hgv_episode(res_tactical, regime="tactical_uncal_hgv", seed=10)
    ep_con = run_hypersonic_hgv_episode(res_consumer, regime="consumer_mems_hgv", seed=10)

    # Physical corridor checks on nominal selfcal_tcn_on
    assert ep_on["initial_mach"] >= 8.0
    assert ep_on["peak_qdot_w_cm2"] > 80.0
    assert ep_on["plasma_blackout_s"] >= 300.0
    assert 80.0 <= ep_on["T_imu_final_c"] <= 105.0
    assert ep_on["tcn_cancellation_pct"] > 90.0

    # Reachable footprint area strictly decreases along actual simulated descent
    fps = ep_on["footprint_snapshots"]
    areas = [f["area_km2"] for f in fps]
    assert len(areas) >= 10
    assert all(areas[i] > areas[i + 1] for i in range(len(areas) - 1))
    assert all(f["edwards_inside"] for f in fps[: len(fps) // 2])

    # Independent Sutton-Graves re-verification directly on logged trajectory states
    re_qdots = [
        sutton_graves_heat_flux_w_cm2(us_std_atm_1976(h)[0], v, ep_on["nose_radius_m"])
        for h, v in zip(ep_on["alt"], ep_on["speed"], strict=True)
    ]
    assert abs(max(re_qdots) - ep_on["peak_qdot_w_cm2"]) / ep_on["peak_qdot_w_cm2"] < 0.02

    # TAEM gate capture separation across regimes
    assert ep_on["taem_gate_captured"] is True
    assert ep_on["taem_miss_m"] <= 500.0
    assert ep_on["final_att_err_deg"] <= 3.0
    assert ep_off["taem_gate_captured"] is False
    assert ep_off["final_att_err_deg"] > 10.0 * ep_on["final_att_err_deg"]
    assert ep_tac["taem_gate_captured"] is False
    assert ep_con["taem_gate_captured"] is False
    assert ep_con["taem_miss_m"] > 50_000.0


def test_build_hypersonic_hgv_truth_cockpit_contract() -> None:
    """build_hypersonic_hgv_truth() exposes all keys required by IMU HOOTL live cockpit."""
    tr = build_hypersonic_hgv_truth(duration_s=750.0, fs_hz=2.0)
    for key in (
        "t",
        "p",
        "v",
        "R",
        "omega_b",
        "f_b",
        "lat",
        "lon",
        "alt",
        "mach",
        "q_dot_w_cm2",
        "plasma_blackout",
        "T_tps_c",
        "T_imu_c",
        "footprint_snapshots",
    ):
        assert key in tr
    assert tr["anchor_lat_deg"] == EDWARDS_LAT_DEG
    assert tr["anchor_lon_deg"] == EDWARDS_LON_DEG
    assert tr["anchor_alt_m"] == EDWARDS_ALT_M
    assert tr["p"].shape == (len(tr["t"]), 3)
    assert tr["R"].shape == (len(tr["t"]), 3, 3)
