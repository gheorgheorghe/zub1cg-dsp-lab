#!/usr/bin/env python3
"""Unit and End-to-End Offline CI Tests for Au & Beck (2001) Subset Simulation."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "host"))

from host.ftrt_subset_simulation import (
    SubsetSimulation,
    run_crude_monte_carlo,
    run_importance_sampling,
    run_subset_simulation,
    u_to_fault_drivers,
)


def _linear_g4(u: np.ndarray) -> float:
    return float(np.sum(u) / 2.0)  # sum_{i=0}^3 u_i / sqrt(4) ~ N(0, 1)


def test_fault_driver_mapping_bounds_and_monotonicity() -> None:
    d_low = u_to_fault_drivers(np.array([-5.0, -5.0, -5.0, -5.0]))
    d_nom = u_to_fault_drivers(np.array([0.0, 0.0, 0.0, 0.0]))
    d_high = u_to_fault_drivers(np.array([6.0, 6.0, 6.0, 6.0]))

    assert math.isclose(d_nom.thermal_ramp_c_per_s, 0.15, rel_tol=1e-6)
    assert math.isclose(d_nom.pyro_shock_dps, 15.0, rel_tol=1e-6)
    assert math.isclose(d_nom.blackout_ext_s, 0.0, abs_tol=1e-9)
    assert math.isclose(d_nom.star_tracker_mult, 1.0, rel_tol=1e-6)

    assert 0.01 <= d_low.thermal_ramp_c_per_s < d_nom.thermal_ramp_c_per_s < d_high.thermal_ramp_c_per_s <= 2.5
    assert 1.0 <= d_low.pyro_shock_dps < d_nom.pyro_shock_dps < d_high.pyro_shock_dps <= 450.0
    assert 0.0 <= d_low.blackout_ext_s <= d_nom.blackout_ext_s < d_high.blackout_ext_s <= 80.0
    assert 1.0 <= d_low.star_tracker_mult <= d_nom.star_tracker_mult < d_high.star_tracker_mult <= 12.0


def test_mmh_stationarity_and_acceptance() -> None:
    # Unconstrained domain: MMH must preserve standard normal N(0, I_2)
    ss = SubsetSimulation(
        eval_fn=lambda u: float(u[0]),
        dim=2,
        threshold=10.0,
        proposal_sigma=1.0,
        seed=123,
    )
    u = np.array([0.5, -0.5], dtype=np.float64)
    y = float(u[0])
    samples = []
    n_moved = 0
    n_acc = 0
    for _ in range(3500):
        u, y, moved, acc, _ = ss._mmh_step(u, y, -1e9)
        if moved:
            n_moved += 1
            if acc:
                n_acc += 1
        samples.append(u.copy())
    arr = np.asarray(samples[500:], dtype=np.float64)
    assert abs(float(np.mean(arr[:, 0]))) < 0.18
    assert abs(float(np.mean(arr[:, 1]))) < 0.18
    assert 0.80 < float(np.std(arr[:, 0])) < 1.22
    assert 0.80 < float(np.std(arr[:, 1])) < 1.22
    assert n_acc == n_moved and n_moved > 2000

    # Constrained half-space u0 >= 1.5: all accepted states must stay inside region
    u = np.array([1.8, 0.0], dtype=np.float64)
    y = float(u[0])
    n_prop = 0
    n_ok = 0
    for _ in range(600):
        u, y, moved, acc, _ = ss._mmh_step(u, y, 1.5)
        assert u[0] >= 1.5 - 1e-12
        if moved:
            n_prop += 1
            if acc:
                n_ok += 1
    acc_rate = n_ok / max(n_prop, 1)
    assert 0.15 < acc_rate < 0.90


def test_subset_simulation_linear_limit_state_1e3_and_1e5() -> None:
    for beta, lo_mult, hi_mult, min_gain in [
        (3.090232, 0.5, 2.0, 4.0),
        (4.264891, 0.25, 4.0, 40.0),
    ]:
        pf_exact = float(norm.sf(beta))
        res = run_subset_simulation(
            eval_fn=_linear_g4,
            dim=4,
            threshold=beta,
            p0=0.1,
            n_per_level=400,
            max_levels=6,
            seed=42,
        )
        assert res["reached_target"] is True
        assert lo_mult * pf_exact <= res["pf_estimate"] <= hi_mult * pf_exact
        assert res["cov"] is not None and math.isfinite(res["cov"]) and res["cov"] > 0.0
        assert res["ci_95"][0] < res["ci_95"][1]
        thresholds = [lv["threshold"] for lv in res["levels"]]
        assert all(thresholds[i] <= thresholds[i + 1] + 1e-12 for i in range(len(thresholds) - 1))
        # Ensure strong efficiency gain over CMC at equivalent CoV
        eq_cmc = (1.0 - pf_exact) / (pf_exact * (res["cov"] ** 2))
        assert eq_cmc > min_gain * res["n_total_evals"]


def test_importance_sampling_unbiasedness_and_ess() -> None:
    beta = 3.5
    pf_exact = float(norm.sf(beta))
    design_u = np.full(4, beta / 2.0, dtype=np.float64)
    res = run_importance_sampling(
        eval_fn=_linear_g4,
        dim=4,
        threshold=beta,
        design_point_u=design_u,
        n_samples=1500,
        seed=77,
    )
    assert res["se"] > 0.0
    assert abs(res["pf_estimate"] - pf_exact) <= 3.0 * res["se"]
    assert 0.0 < res["ess"] <= res["n_samples"]
    assert 0.0 < res["ess_fail"] <= res["n_hits"]
    assert res["ci_95"][0] <= res["pf_estimate"] <= res["ci_95"][1]


def test_cmc_wilson_ci_handles_zero_hits() -> None:
    res = run_crude_monte_carlo(
        eval_fn=_linear_g4,
        dim=4,
        threshold=6.0,
        n_samples=100,
        seed=9,
    )
    assert res["n_hits"] == 0
    assert res["pf_estimate"] == 0.0
    assert res["cov"] is None
    assert res["ci_95"][0] == 0.0
    assert 0.01 < res["ci_95"][1] < 0.06


def test_cli_mock_end_to_end_json_schema(tmp_path: Path) -> None:
    out_json = tmp_path / "ftrt_subset_sim_bench.json"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "host" / "ftrt_subset_simulation.py"),
        "--mock",
        "--n-per-level",
        "120",
        "--cmc-samples",
        "150",
        "--is-samples",
        "100",
        "--seed",
        "42",
        "--out",
        str(out_json),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    assert "Subset Simulation (simulated)" in proc.stdout
    assert out_json.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    required_keys = {
        "provenance",
        "seed",
        "command",
        "git_sha",
        "levels",
        "pf_estimate",
        "cov",
        "ci_95",
        "n_total_evals",
        "cmc_crosscheck",
        "is_baseline",
        "top_failure_points",
        "u_samples_by_level",
        "timing",
    }
    assert required_keys.issubset(data.keys())
    assert data["provenance"] == "simulated"
    assert data["seed"] == 42
    assert len(data["levels"]) >= 1
    assert len(data["u_samples_by_level"]) == len(data["levels"])
    for lv in data["levels"]:
        for k in ("level", "threshold", "p_k", "gamma_k", "cov_k", "n_evals"):
            assert k in lv
    for k in ("wall_s", "evals_per_s", "ftrt_x"):
        assert k in data["timing"] and data["timing"][k] >= 0.0
    assert "ess" in data["is_baseline"]
    assert "cmc_at_intermediate" in data["cmc_crosscheck"]
    assert data["nominal_eval"]["miss_distance_m"] < 5.0
    assert len(data["top_failure_points"]) <= 10
    for fp in data["top_failure_points"]:
        assert len(fp["u"]) == 4
        assert fp["miss_distance_m"] >= data["threshold_m"]
