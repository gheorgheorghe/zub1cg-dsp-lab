#!/usr/bin/env python3
"""Offline CI & Formal Invariant Tests for T4 Direct HIL Neural FDI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "host"))

from host.ftrt_hil_neural_fdi import (
    BIAS_ROM_BYTES,
    C_HID,
    C_IN,
    DILATIONS,
    FAULT_CLASSES,
    K_SZ,
    RECEPTIVE_FIELD,
    TOTAL_PARAMS,
    TOTAL_WEIGHTS,
    WEIGHT_ROM_BYTES,
    SlidingWindowGLRT,
    _conv1d_bwd_f32,
    _conv1d_fwd_f32,
    compute_auroc,
    int8_fdi_forward_numpy,
    int8_fdi_streaming_reference,
    quantize_features_q8,
    run_hil_neural_fdi_campaign,
    verify_int8_parity_numpy,
    verify_strict_causality,
)


def _random_int8_model(seed: int = 123) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    weights = {
        "w1": rng.integers(-64, 65, size=(C_HID, C_IN, K_SZ), dtype=np.int8),
        "w2": rng.integers(-48, 49, size=(C_HID, C_HID, K_SZ), dtype=np.int8),
        "w3": rng.integers(-48, 49, size=(C_HID, C_HID, K_SZ), dtype=np.int8),
        "wh": rng.integers(-64, 65, size=(C_HID,), dtype=np.int8),
    }
    biases = {
        "b1": rng.integers(-4096, 4097, size=(C_HID,), dtype=np.int32),
        "b2": rng.integers(-4096, 4097, size=(C_HID,), dtype=np.int32),
        "b3": rng.integers(-4096, 4097, size=(C_HID,), dtype=np.int32),
        "bh": rng.integers(-8192, 8193, size=(1,), dtype=np.int32),
    }
    return weights, biases


def test_architecture_constants_and_footprint() -> None:
    assert C_IN == 4
    assert C_HID == 12
    assert K_SZ == 3
    assert DILATIONS == (1, 4, 16)
    assert RECEPTIVE_FIELD == 43
    assert TOTAL_WEIGHTS == 1020
    assert TOTAL_PARAMS == 1057
    assert WEIGHT_ROM_BYTES == 1020
    assert BIAS_ROM_BYTES == 148


def test_int8_zero_lsb_parity_and_tuple_api() -> None:
    rng = np.random.default_rng(77)
    w, b = _random_int8_model(77)
    # Include extreme int16 values to exercise clamp & rounding behavior
    x_q8 = rng.integers(-12000, 12001, size=(3, C_IN, 96), dtype=np.int16)
    x_q8[0, :, 10] = np.array([-32768, 32767, -16384, 16383], dtype=np.int16)

    parity = verify_int8_parity_numpy(x_q8, w, b, n_check_seqs=3)
    assert parity["max_lsb_diff"] == 0
    assert parity["streaming_vs_vectorized_max_lsb"] == 0

    # Verify 2D input and tuple weights/biases match dict API bit-for-bit
    y_dict = int8_fdi_forward_numpy(x_q8[0], w, b)
    y_tup = int8_fdi_forward_numpy(
        x_q8[0],
        (w["w1"], w["w2"], w["w3"], w["wh"]),
        (b["b1"], b["b2"], b["b3"], b["bh"]),
    )
    y_stream = int8_fdi_streaming_reference(x_q8[0], w, b)
    assert y_dict.dtype == np.int16
    assert y_dict.shape == (96,)
    assert np.array_equal(y_dict, y_tup)
    assert np.array_equal(y_dict, y_stream)


def test_strict_causality_check() -> None:
    w, b = _random_int8_model(314)
    res = verify_strict_causality(w, b, seq_len=128, cut_idx=64, seed=9)
    assert res["pass"] is True
    assert res["max_prefix_lsb_diff"] == 0
    assert res["max_suffix_lsb_diff"] > 0


def test_quantize_features_q8_bounds() -> None:
    x_phys = np.array([[0.0, 0.5, -0.5, 1000.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 16.0, -16.0, -9000.0]])
    xq = quantize_features_q8(x_phys)
    assert xq.dtype == np.int16
    assert int(xq[0, 1]) == 256
    assert int(xq[0, 2]) == -256
    assert int(xq[0, 3]) == 32767
    assert int(xq[3, 1]) == 256
    assert int(xq[3, 2]) == -256
    assert int(xq[3, 3]) == -32768


def test_numpy_conv1d_backward_finite_diff() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 0.5, size=(2, 4, 18)).astype(np.float64)
    w = rng.normal(0.0, 0.3, size=(3, 4, 3)).astype(np.float64)
    b = rng.normal(0.0, 0.1, size=(3,)).astype(np.float64)
    dil = 4
    y, xp = _conv1d_fwd_f32(x, w, b, dil)
    dy = rng.normal(0.0, 0.4, size=y.shape).astype(np.float64)
    dx, dw, db = _conv1d_bwd_f32(dy, xp, w, dil)

    eps = 1e-6
    y_p, _ = _conv1d_fwd_f32(x, w + np.eye(1) * 0.0, b, dil)
    assert np.allclose(y_p, y)

    # Check scalar directional derivative for random perturbations of w, b, x
    dw_fd = np.zeros_like(w)
    for idx in np.ndindex(w.shape):
        wp = w.copy()
        wm = w.copy()
        wp[idx] += eps
        wm[idx] -= eps
        dw_fd[idx] = np.sum((_conv1d_fwd_f32(x, wp, b, dil)[0] - _conv1d_fwd_f32(x, wm, b, dil)[0]) * dy) / (2.0 * eps)
    assert np.max(np.abs(dw - dw_fd)) < 1e-6

    db_fd = np.zeros_like(b)
    for j in range(b.shape[0]):
        bp = b.copy()
        bm = b.copy()
        bp[j] += eps
        bm[j] -= eps
        db_fd[j] = np.sum((_conv1d_fwd_f32(x, w, bp, dil)[0] - _conv1d_fwd_f32(x, w, bm, dil)[0]) * dy) / (2.0 * eps)
    assert np.max(np.abs(db - db_fd)) < 1e-6

    dx_fd = np.zeros_like(x)
    for idx in ((0, 1, 3), (1, 3, 12), (0, 2, 17)):
        xp_i = x.copy()
        xm_i = x.copy()
        xp_i[idx] += eps
        xm_i[idx] -= eps
        dx_fd[idx] = np.sum((_conv1d_fwd_f32(xp_i, w, b, dil)[0] - _conv1d_fwd_f32(xm_i, w, b, dil)[0]) * dy) / (2.0 * eps)
        assert abs(dx[idx] - dx_fd[idx]) < 1e-6


def test_auroc_exact_properties() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    assert abs(compute_auroc(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])) - 1.0) < 1e-12
    assert abs(compute_auroc(y, np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])) - 0.0) < 1e-12
    assert abs(compute_auroc(y, np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-12


def test_glrt_baseline_sanity() -> None:
    rng = np.random.default_rng(2026)
    healthy_tr = rng.normal(0.0, 0.02, size=(20, 120, 3))
    glrt = SlidingWindowGLRT(window=12, shrinkage=0.05).fit(healthy_tr)

    healthy_te = rng.normal(0.0, 0.02, size=(10, 120, 3))
    faulted_te = rng.normal(0.0, 0.02, size=(10, 120, 3))
    faulted_te[:, 60:, 1] += 0.50  # 25-sigma bias step on Y axis

    s_h = glrt.score_batch(healthy_te)[:, 50:]
    s_f = glrt.score_batch(faulted_te)[:, 65:]
    y = np.concatenate([np.zeros(s_h.size, dtype=np.int32), np.ones(s_f.size, dtype=np.int32)])
    s = np.concatenate([s_h.ravel(), s_f.ravel()])
    assert compute_auroc(y, s) > 0.999


def test_campaign_mock_disjoint_seeds_and_schema() -> None:
    res = run_hil_neural_fdi_campaign(
        mock=True,
        train_gpu=False,
        n_train=32,
        n_val=16,
        n_test=24,
        seq_len=160,
        epochs=30,
        seed=4242,
    )
    assert res["provenance"] == "simulated"
    tr_s = set(res["train_seeds"])
    va_s = set(res["val_seeds"])
    te_s = set(res["test_seeds"])
    assert tr_s.isdisjoint(va_s)
    assert tr_s.isdisjoint(te_s)
    assert va_s.isdisjoint(te_s)

    assert res["causality_check"]["pass"] is True
    assert res["parity_check"]["max_lsb_diff"] == 0

    for key in ("classical_glrt", "float64_tcn_int8", "silicon_hil_tcn_int8"):
        m = res["methods"][key]
        for field in (
            "far_pct",
            "mdr_pct",
            "event_mdr_pct",
            "f1",
            "auroc",
            "ttd_median_ms",
            "ttd_p95_ms",
            "macs_per_inference",
            "param_count",
            "weight_rom_bytes",
            "harvest_wall_s",
            "train_wall_s",
            "infer_wall_s",
            "per_fault_class",
        ):
            assert field in m, f"Missing {field} in {key}"
        assert 0.0 <= m["auroc"] <= 1.0
        assert 0.0 <= m["f1"] <= 1.0

    assert res["methods"]["float64_tcn_int8"]["max_lsb_diff"] == 0
    assert res["methods"]["silicon_hil_tcn_int8"]["max_lsb_diff"] == 0
    assert "float64_val_threshold_test_far_pct" in res["methods"]["float64_tcn_int8"]
    assert res["methods"]["float64_tcn_int8"]["mdr_pct"] < 100.0

    trace_types = {t["fault_type"] for t in res["representative_traces"]}
    assert set(FAULT_CLASSES).issubset(trace_types)
    assert "healthy" in trace_types


def test_cli_mock_writes_valid_json(tmp_path: Path) -> None:
    out_json = tmp_path / "ftrt_hil_fdi_bench.json"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "host" / "ftrt_hil_neural_fdi.py"),
        "--mock",
        "--n-train",
        "24",
        "--n-val",
        "12",
        "--n-test",
        "16",
        "--seq-len",
        "150",
        "--epochs",
        "25",
        "--out",
        str(out_json),
    ]
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["provenance"] == "simulated"
    assert payload["parity_check"]["max_lsb_diff"] == 0
    assert payload["causality_check"]["pass"] is True
    assert payload["git_sha"] != ""
    assert len(payload["methods"]) == 4
    assert "glrt_4ch_temp_regressed" in payload["methods"]
