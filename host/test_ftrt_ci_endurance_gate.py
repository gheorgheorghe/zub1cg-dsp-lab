#!/usr/bin/env python3
"""Unit tests for host/ftrt_ci_endurance_gate.py (offline CI, zero hardware access)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "host"))

import host.ftrt_ci_endurance_gate as gate_mod
from host.train_export_pl_tcn_int8 import int8_streaming_golden


def test_schuler_analytical_period_and_energy_conservation() -> None:
    """Zero-noise symplectic Schuler loop matches analytical T_S and conserves energy."""
    expected_ts = 2.0 * math.pi * math.sqrt(6_371_000.0 / 9.80665)
    assert math.isclose(gate_mod.SCHULER_PERIOD_S, expected_ts, rel_tol=1e-9)
    assert 5055.0 < gate_mod.SCHULER_PERIOD_S < 5070.0

    # Verify Earth-rate components at 37.4 deg N
    assert math.isclose(
        gate_mod.OMEGA_N_RADS,
        7.292115e-5 * math.cos(math.radians(37.4)),
        rel_tol=1e-9,
    )
    assert math.isclose(
        gate_mod.OMEGA_D_RADS,
        -7.292115e-5 * math.sin(math.radians(37.4)),
        rel_tol=1e-9,
    )

    t_s = np.arange(0.0, 3600.0, 0.1)
    sch = gate_mod.simulate_schuler_loop(
        t_s,
        np.zeros_like(t_s),
        init_tilt_rad=3.5e-4,
    )
    p_est = gate_mod.estimate_schuler_period_s(t_s, sch["vel_err_mps"])
    err_pct = 100.0 * abs(p_est - expected_ts) / expected_ts
    assert err_pct < 0.05

    e0 = float(sch["energy_j_kg"][0])
    rel_drift_pct = 100.0 * float(np.max(np.abs(sch["energy_j_kg"] - e0)) / e0)
    assert rel_drift_pct < 1e-8


def test_tcn_sv_rom_matches_reference_vectors_bit_exact() -> None:
    """Weights parsed from mems_tcn_hyst_int8.sv match pl_tcn_int8_vectors.json to 0 LSB."""
    vec_path = REPO_ROOT / "sim" / "pl_tcn_int8_vectors.json"
    vecs = json.loads(vec_path.read_text(encoding="utf-8"))
    dT_q8 = np.array(vecs["dT_cycle_q8"], dtype=np.int32)
    expected = np.array(vecs["expected_mdph"], dtype=np.int32)

    q = gate_mod._load_tcn_weights_from_sv()
    got = int8_streaming_golden(q, dT_q8)
    assert np.array_equal(got, expected)


def test_mock_nominal_cli_passes_and_schema_complete(tmp_path: Path) -> None:
    """Nominal --mock CLI invocation exits 0 and writes a complete JSON receipt."""
    out_json = tmp_path / "ftrt_ci_endurance_mock.json"
    rc = gate_mod.main(["--mock", "--out", str(out_json)])
    assert rc == 0
    assert out_json.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["provenance"] == "mock_calibrated_model"
    assert data["passed"] is True
    assert data["inject_fault"] == "none"
    assert isinstance(data["seed"], int)
    assert isinstance(data["command"], str) and data["command"]
    assert isinstance(data["git_sha"], str) and data["git_sha"]

    # All 5 required gates present and passing
    expected_gates = {
        "heading_error_deg",
        "schuler_period_err_pct",
        "adev_1s_dph",
        "tcn_hysteresis_cancel_pct",
        "wall_time_s",
    }
    assert set(data["gates"].keys()) == expected_gates
    for name, info in data["gates"].items():
        assert {"value", "limit", "passed"}.issubset(info.keys()), f"Missing keys in gate {name}"
        assert info["passed"] is True, f"Expected gate {name} to pass: {info}"

    # Timing schema
    tm = data["timing"]
    for key in ("wall_time_s", "sim_duration_s", "ftrt_x", "hw_capture_s", "nav_eval_s"):
        assert key in tm
    assert tm["sim_duration_s"] == pytest.approx(3600.0)
    assert tm["wall_time_s"] < 30.0

    # Downsampled time-series schema
    ts = data["timeseries"]
    for key in (
        "t_s",
        "heading_err_deg",
        "schuler_vel_err_mps",
        "dT_c",
        "bias_uncomp_dph",
        "bias_tcn_comp_dph",
        "adev_taus_s",
        "adev_dph",
    ):
        assert key in ts and len(ts[key]) > 10

    n_ts = len(ts["t_s"])
    for key in ("heading_err_deg", "schuler_vel_err_mps", "dT_c", "bias_uncomp_dph", "bias_tcn_comp_dph"):
        assert len(ts[key]) == n_ts
    assert len(ts["adev_taus_s"]) == len(ts["adev_dph"])

    # TCN compensation dramatically outperforms uncompensated soak
    assert data["physics"]["tcn_cancel_pct"] >= 90.0
    assert data["physics"]["schuler_peak_vel_comp_mps"] < 0.05 * data["physics"]["schuler_peak_vel_uncomp_mps"]


def test_inject_fault_bias_spike_fails_heading_gate(tmp_path: Path) -> None:
    """Injecting a persistent gyro bias spike fails the heading_error_deg gate and exits non-zero."""
    out_json = tmp_path / "ftrt_ci_endurance_bias_spike.json"
    rc = gate_mod.main(["--mock", "--inject-fault", "bias_spike", "--out", str(out_json)])
    assert rc != 0

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["passed"] is False
    assert data["inject_fault"] == "bias_spike"
    assert data["gates"]["heading_error_deg"]["passed"] is False
    assert data["gates"]["heading_error_deg"]["value"] > 2.0


def test_inject_fault_tcn_off_fails_tcn_gate(tmp_path: Path) -> None:
    """Disabling PL INT8 TCN fails the tcn_hysteresis_cancel_pct gate and exits non-zero."""
    out_json = tmp_path / "ftrt_ci_endurance_tcn_off.json"
    rc = gate_mod.main(["--mock", "--inject-fault", "tcn_off", "--out", str(out_json)])
    assert rc != 0

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["passed"] is False
    assert data["inject_fault"] == "tcn_off"
    assert data["gates"]["tcn_hysteresis_cancel_pct"]["passed"] is False
    assert data["gates"]["tcn_hysteresis_cancel_pct"]["value"] < 1.0


def test_evaluate_ci_gate_silicon_ftrt_requirement() -> None:
    """Silicon mode enforces ftrt_x >= 120.0 in addition to wall_time_s < 30.0."""
    base_metrics = {
        "heading_error_deg": 0.18,
        "schuler_period_err_pct": 0.01,
        "adev_1s_dph": 2.2,
        "arw_slope": -0.50,
        "tcn_hysteresis_cancel_pct": 98.4,
        "wall_time_s": 24.5,
        "ftrt_x": 146.9,
    }
    ok_si, gates_si = gate_mod.evaluate_ci_gate(base_metrics, silicon_mode=True)
    assert ok_si is True
    assert gates_si["wall_time_s"]["passed"] is True

    slow_metrics = dict(base_metrics, wall_time_s=28.0, ftrt_x=95.0)
    ok_slow, gates_slow = gate_mod.evaluate_ci_gate(slow_metrics, silicon_mode=True)
    assert ok_slow is False
    assert gates_slow["wall_time_s"]["passed"] is False

    # Same 95x passes offline mock check if under 30s
    ok_mock, _ = gate_mod.evaluate_ci_gate(slow_metrics, silicon_mode=False)
    assert ok_mock is True
