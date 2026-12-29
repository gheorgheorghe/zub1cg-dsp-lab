#!/usr/bin/env python3
"""Independent First-Principles Verification & Falsification Oracle for T2, T4, and T5.

Strictly derives every analytical reference, bit-exact integer loop, causality oracle,
Schuler physics equation, and negative fault-injection check from scratch without
copying internal implementation equations from the modules under test:
  - Pillar 1 (T2): `host/ftrt_subset_simulation.py` (Au & Beck Subset Simulation & IS)
  - Pillar 2 (T4): `host/ftrt_hil_neural_fdi.py` (Strict causality, 0-LSB INT8 TCN, leakage)
  - Pillar 3 (T5): `host/ftrt_ci_endurance_gate.py` (Schuler/Earth-rate physics & negative gates)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "host"))

from host.ftrt_ci_endurance_gate import (
    DEFAULT_FS_NAV_HZ,
    LATITUDE_DEG,
    OMEGA_D_RADS,
    OMEGA_EARTH_RADS,
    OMEGA_N_RADS,
    SCHULER_PERIOD_S,
    estimate_schuler_period_s,
    run_ci_endurance_mission,
    simulate_gyrocompass_phase,
    simulate_schuler_loop,
)
from host.ftrt_hil_neural_fdi import (
    ACT_SCALE,
    C_HID,
    C_IN,
    DILATIONS,
    K_SZ,
    SlidingWindowGLRT,
    WARMUP_STEPS,
    calibrate_threshold_for_far,
    int8_fdi_forward_numpy,
    quantize_features_q8,
    run_hil_neural_fdi_campaign,
)
from host.ftrt_subset_simulation import (
    run_importance_sampling,
    run_subset_simulation,
)


# ============================================================================
# Pillar 1: T2 Subset Simulation Analytical & Statistical Falsification
# ============================================================================


def _indep_linear_limit_state(u: np.ndarray) -> float:
    """g(U) = (1 / sqrt(d)) * sum(U_i); exact P(g(U) >= beta) = 1 - Phi(beta)."""
    return float(np.sum(u) / math.sqrt(len(u)))


def _indep_2d_series_limit_state(u: np.ndarray) -> float:
    """g(u1, u2) = max(u1, u2); exact P(g(U) >= beta) = 1 - Phi(beta)^2."""
    return float(max(u[0], u[1]))


def _indep_cmc_evals_for_cov(pf_exact: float, target_cov: float) -> float:
    """First-principles binomial CMC evals needed to hit CoV: N = (1 - p) / (p * cov^2)."""
    return (1.0 - pf_exact) / (pf_exact * target_cov * target_cov)


def _assert_thresholds_monotone(levels: list[dict]) -> None:
    thresholds = [float(lv["threshold"]) for lv in levels]
    assert len(thresholds) >= 1
    for i in range(1, len(thresholds)):
        assert thresholds[i] >= thresholds[i - 1] - 1e-12, (
            f"Non-monotonic Subset Simulation thresholds: {thresholds}"
        )


def test_t2_linear_limit_state_1e3_and_efficiency() -> None:
    """Exact 4D linear limit state at beta = 3.0902 (P_f ~= 1.000e-3)."""
    dim = 4
    beta = 3.0902
    pf_exact = float(norm.sf(beta))
    assert abs(pf_exact - 1e-3) / 1e-3 < 0.01

    res = run_subset_simulation(
        _indep_linear_limit_state,
        dim=dim,
        threshold=beta,
        p0=0.1,
        n_per_level=500,
        max_levels=5,
        seed=101,
    )
    pf_est = float(res["pf_estimate"])
    cov = float(res["cov"])
    n_evals = int(res["n_total_evals"])

    assert res["reached_target"] is True
    assert math.isfinite(cov) and cov > 0.0
    assert 0.5 * pf_exact <= pf_est <= 2.0 * pf_exact, (
        f"SS P_f={pf_est:.4e} outside [0.5x, 2x] of exact {pf_exact:.4e}"
    )
    _assert_thresholds_monotone(res["levels"])

    # At P_f = 1e-3, theoretical Au & Beck (p0=0.1) speedup over CMC is ~5-8x; at 1e-5 it exceeds 100x.
    n_cmc_equiv = _indep_cmc_evals_for_cov(pf_exact, cov)
    assert n_cmc_equiv >= 4.0 * n_evals, (
        f"Expected >=4x CMC speedup at 1e-3; got n_cmc={n_cmc_equiv:.0f}, n_ss={n_evals}"
    )


def test_t2_linear_limit_state_1e5_and_efficiency() -> None:
    """Exact 4D linear limit state at beta = 4.2649 (P_f ~= 1.000e-5)."""
    dim = 4
    beta = 4.2649
    pf_exact = float(norm.sf(beta))
    assert abs(pf_exact - 1e-5) / 1e-5 < 0.01

    res = run_subset_simulation(
        _indep_linear_limit_state,
        dim=dim,
        threshold=beta,
        p0=0.1,
        n_per_level=800,
        max_levels=7,
        seed=202,
    )
    pf_est = float(res["pf_estimate"])
    cov = float(res["cov"])
    n_evals = int(res["n_total_evals"])

    assert res["reached_target"] is True
    assert math.isfinite(cov) and cov > 0.0
    assert 0.25 * pf_exact <= pf_est <= 4.0 * pf_exact, (
        f"SS P_f={pf_est:.4e} outside [0.25x, 4x] of exact {pf_exact:.4e}"
    )
    _assert_thresholds_monotone(res["levels"])

    # Log-normal 95% CI sanity
    lo, hi = res["ci_95"]
    assert 0.0 < lo <= pf_est <= hi <= 1.0

    # Equivalent CMC sample count for same CoV must be massively larger (>=10x)
    n_cmc_equiv = _indep_cmc_evals_for_cov(pf_exact, cov)
    assert n_cmc_equiv >= 10.0 * n_evals, (
        f"Expected >=10x CMC speedup at 1e-5; got n_cmc={n_cmc_equiv:.0f}, n_ss={n_evals}"
    )


def test_t2_2d_series_system_limit_state() -> None:
    """Exact 2D series system g(u1, u2) = max(u1, u2) - beta, P_f = 1 - Phi(beta)^2."""
    beta = 3.50
    pf_exact = float(1.0 - norm.cdf(beta) ** 2)

    res = run_subset_simulation(
        _indep_2d_series_limit_state,
        dim=2,
        threshold=beta,
        p0=0.1,
        n_per_level=600,
        max_levels=6,
        seed=303,
    )
    pf_est = float(res["pf_estimate"])
    cov = float(res["cov"])

    assert res["reached_target"] is True
    assert math.isfinite(cov) and cov > 0.0
    assert 0.4 * pf_exact <= pf_est <= 2.5 * pf_exact, (
        f"Series SS P_f={pf_est:.4e} vs exact {pf_exact:.4e}"
    )
    _assert_thresholds_monotone(res["levels"])


def test_t2_importance_sampling_unbiased_and_ess() -> None:
    """Verify shifted-Gaussian IS matches analytical P_f within 3 SE and reports valid ESS."""
    dim = 4
    beta = 4.2649
    pf_exact = float(norm.sf(beta))
    # Analytical MPP (most probable point) on the linear hyperplane
    u_star = np.full(dim, beta / math.sqrt(dim), dtype=np.float64)

    n_samples = 2000
    res = run_importance_sampling(
        _indep_linear_limit_state,
        dim=dim,
        threshold=beta,
        design_point_u=u_star,
        n_samples=n_samples,
        seed=404,
    )
    pf_est = float(res["pf_estimate"])
    se = float(res["se"])
    ess = float(res["ess"])

    assert math.isfinite(se) and se > 0.0
    assert abs(pf_est - pf_exact) <= 3.0 * se, (
        f"IS biased: pf_est={pf_est:.4e}, exact={pf_exact:.4e}, 3*se={3.0 * se:.4e}"
    )
    assert 1.0 <= ess <= n_samples
    assert math.isclose(float(res["ess_ratio"]), ess / n_samples, rel_tol=1e-9)
    assert 1 <= int(res["n_hits"]) < n_samples

    # Cross-check IS on single branch of 2D system (u_1 >= beta_s) centered at its exact MPP [beta_s, 0]
    beta_s = 3.2
    pf_branch = float(norm.sf(beta_s))
    res_b = run_importance_sampling(
        lambda u: float(u[0]),
        dim=2,
        threshold=beta_s,
        design_point_u=[beta_s, 0.0],
        n_samples=2500,
        seed=505,
    )
    assert abs(float(res_b["pf_estimate"]) - pf_branch) <= 3.0 * float(res_b["se"])
    assert 1.0 <= float(res_b["ess"]) <= 2500.0

    # Cross-check IS on full 2D series system max(u1, u2) >= beta_m at moderate beta where N([0.5*beta_m, 0.5*beta_m], I) covers both branches
    beta_m = 2.0
    pf_series = float(1.0 - norm.cdf(beta_m) ** 2)
    res_s = run_importance_sampling(
        _indep_2d_series_limit_state,
        dim=2,
        threshold=beta_m,
        design_point_u=[0.5 * beta_m, 0.5 * beta_m],
        n_samples=2500,
        seed=606,
    )
    assert abs(float(res_s["pf_estimate"]) - pf_series) <= 3.0 * float(res_s["se"])
    assert 1.0 <= float(res_s["ess"]) <= 2500.0


def test_t2_level_monotonicity_across_seeds() -> None:
    """Intermediate thresholds c_0 <= c_1 <= ... <= c_m must hold across varied seeds/dims."""
    for seed in (1, 7, 19, 42):
        res = run_subset_simulation(
            lambda u: float(np.linalg.norm(u)),
            dim=4,
            threshold=4.8,
            p0=0.1,
            n_per_level=200,
            max_levels=6,
            seed=seed,
        )
        _assert_thresholds_monotone(res["levels"])
        assert res["n_total_evals"] > 0


# ============================================================================
# Pillar 2: T4 Direct HIL Neural FDI Falsification
# ============================================================================


def _make_random_q_params(seed: int, scale_w: int = 36, bias_span: int = 2000) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    w1 = rng.integers(-scale_w, scale_w + 1, size=(C_HID, C_IN, K_SZ), dtype=np.int8)
    w2 = rng.integers(-scale_w, scale_w + 1, size=(C_HID, C_HID, K_SZ), dtype=np.int8)
    w3 = rng.integers(-scale_w, scale_w + 1, size=(C_HID, C_HID, K_SZ), dtype=np.int8)
    wh = rng.integers(-scale_w, scale_w + 1, size=(C_HID,), dtype=np.int8)
    b1 = rng.integers(-bias_span, bias_span + 1, size=(C_HID,), dtype=np.int32)
    b2 = rng.integers(-bias_span, bias_span + 1, size=(C_HID,), dtype=np.int32)
    b3 = rng.integers(-bias_span, bias_span + 1, size=(C_HID,), dtype=np.int32)
    bh = rng.integers(-bias_span, bias_span + 1, size=(1,), dtype=np.int32)
    return {"w1": w1, "w2": w2, "w3": w3, "wh": wh}, {"b1": b1, "b2": b2, "b3": b3, "bh": bh}


def _indep_causal_conv1d_loop(
    x_q8: list[list[int]],
    w_q6: list[list[list[int]]],
    b_q14: list[int],
    dilation: int,
    apply_relu: bool,
) -> list[list[int]]:
    """Pure Python integer loop implementation of causal Conv1d (no NumPy ops)."""
    c_out = len(w_q6)
    c_in = len(w_q6[0])
    k_sz = len(w_q6[0][0])
    seq_len = len(x_q8[0])
    out = [[0] * seq_len for _ in range(c_out)]
    for t in range(seq_len):
        for o in range(c_out):
            acc = int(b_q14[o])
            for ic in range(c_in):
                for tap in range(k_sz):
                    # Causal indexing: oldest tap is t - (k_sz - 1) * d, newest is t
                    src_t = t - (k_sz - 1 - tap) * dilation
                    x_val = int(x_q8[ic][src_t]) if src_t >= 0 else 0
                    acc += int(w_q6[o][ic][tap]) * x_val
            val = (acc + 32) >> 6
            if apply_relu and val < 0:
                val = 0
            if val < -32768:
                val = -32768
            elif val > 32767:
                val = 32767
            out[o][t] = val
    return out


def _indep_int8_tcn_pure_python(x_q8_2d: np.ndarray, weights_q6: dict, biases_q14: dict) -> np.ndarray:
    """From-scratch pure Python bit-exact INT8 causal dilated TCN oracle."""
    x_list = [[int(v) for v in row] for row in x_q8_2d]
    h1 = _indep_causal_conv1d_loop(
        x_list, weights_q6["w1"].tolist(), biases_q14["b1"].tolist(), DILATIONS[0], apply_relu=True
    )
    h2 = _indep_causal_conv1d_loop(
        h1, weights_q6["w2"].tolist(), biases_q14["b2"].tolist(), DILATIONS[1], apply_relu=True
    )
    h3 = _indep_causal_conv1d_loop(
        h2, weights_q6["w3"].tolist(), biases_q14["b3"].tolist(), DILATIONS[2], apply_relu=True
    )
    wh = [int(v) for v in weights_q6["wh"].tolist()]
    bh = int(biases_q14["bh"][0])
    seq_len = len(x_list[0])
    logits = np.zeros(seq_len, dtype=np.int16)
    for t in range(seq_len):
        acc = bh
        for ic in range(len(wh)):
            acc += wh[ic] * h3[ic][t]
        val = (acc + 32) >> 6
        if val < -32768:
            val = -32768
        elif val > 32767:
            val = 32767
        logits[t] = np.int16(val)
    return logits


def test_t4_strict_causality_oracle() -> None:
    """Perturbing x[:, 40:] by +10000 MUST produce identically 0 difference for all t < 40."""
    seq_len = 80
    cut_t0 = 40
    rng = np.random.default_rng(777)
    w, b = _make_random_q_params(seed=888, scale_w=48, bias_span=4000)

    # 2D input check
    x_2d = rng.integers(-2000, 2001, size=(C_IN, seq_len), dtype=np.int16)
    x_2d_pert = x_2d.copy()
    x_2d_pert[:, cut_t0:] = np.clip(x_2d_pert[:, cut_t0:].astype(np.int32) + 10000, -32768, 32767).astype(np.int16)

    y_base_2d = int8_fdi_forward_numpy(x_2d, w, b)
    y_pert_2d = int8_fdi_forward_numpy(x_2d_pert, w, b)
    assert np.array_equal(y_base_2d[:cut_t0], y_pert_2d[:cut_t0]), (
        "Causality violation detected in 2D int8_fdi_forward_numpy!"
    )
    # Sanity: perturbation must actually affect future outputs
    assert not np.array_equal(y_base_2d[cut_t0:], y_pert_2d[cut_t0:])

    # 3D batched input check
    x_3d = rng.integers(-2000, 2001, size=(3, C_IN, seq_len), dtype=np.int16)
    x_3d_pert = x_3d.copy()
    x_3d_pert[:, :, cut_t0:] = np.clip(x_3d_pert[:, :, cut_t0:].astype(np.int32) + 10000, -32768, 32767).astype(
        np.int16
    )
    y_base_3d = int8_fdi_forward_numpy(x_3d, w, b)
    y_pert_3d = int8_fdi_forward_numpy(x_3d_pert, w, b)
    assert np.array_equal(y_base_3d[:, :cut_t0], y_pert_3d[:, :cut_t0]), (
        "Causality violation detected in 3D batched int8_fdi_forward_numpy!"
    )


def test_t4_independent_bit_exact_int8_reference() -> None:
    """Pure Python loop reference must match int8_fdi_forward_numpy with max_lsb_diff == 0."""
    # Case 1: Nominal random weights/activations spanning negative & positive logits
    rng = np.random.default_rng(1234)
    w_nom, b_nom = _make_random_q_params(seed=1235, scale_w=40, bias_span=3000)
    x_nom = rng.integers(-1500, 1501, size=(C_IN, 64), dtype=np.int16)

    got_nom = int8_fdi_forward_numpy(x_nom, w_nom, b_nom)
    exp_nom = _indep_int8_tcn_pure_python(x_nom, w_nom, b_nom)
    max_diff_nom = int(np.max(np.abs(got_nom.astype(np.int64) - exp_nom.astype(np.int64))))
    assert max_diff_nom == 0, f"INT8 nominal mismatch: max_lsb_diff={max_diff_nom}"

    # Case 2: Extreme saturation stress test (full [-127, 127] weights & large int16 inputs)
    w_sat, b_sat = _make_random_q_params(seed=5678, scale_w=127, bias_span=250_000)
    x_sat = rng.integers(-32768, 32768, size=(C_IN, 50), dtype=np.int16)

    got_sat = int8_fdi_forward_numpy(x_sat, w_sat, b_sat)
    exp_sat = _indep_int8_tcn_pure_python(x_sat, w_sat, b_sat)
    max_diff_sat = int(np.max(np.abs(got_sat.astype(np.int64) - exp_sat.astype(np.int64))))
    assert max_diff_sat == 0, f"INT8 saturation mismatch: max_lsb_diff={max_diff_sat}"
    # Confirm saturation clamps actually exercised
    assert np.any(np.abs(exp_sat.astype(np.int32)) == 32767) or np.any(exp_sat == -32768)


def test_t4_zero_leakage_and_healthy_vs_50dps_step() -> None:
    """Verify disjoint train/val/test seeds, healthy FAR below ceiling, and 50 dps detection."""
    res = run_hil_neural_fdi_campaign(
        mock=True,
        train_gpu=False,
        n_train=24,
        n_val=12,
        n_test=16,
        seq_len=140,
        epochs=20,
        seed=2026,
        target_far_pct=1.0,
    )
    tr_s = set(res["train_seeds"])
    va_s = set(res["val_seeds"])
    te_s = set(res["test_seeds"])
    assert len(tr_s) == 24 and len(va_s) == 12 and len(te_s) == 16
    assert tr_s.isdisjoint(te_s), "Train/test seed leakage detected!"
    assert tr_s.isdisjoint(va_s), "Train/val seed leakage detected!"
    assert va_s.isdisjoint(te_s), "Val/test seed leakage detected!"

    # Also verify direct detector behavior: 0-fault healthy stream vs massive 50 dps bias step
    rng = np.random.default_rng(9999)
    n_h = 12
    seq_len = 160
    healthy_train = rng.normal(0.0, 0.015, size=(n_h, seq_len, 3))
    healthy_val = rng.normal(0.0, 0.015, size=(n_h, seq_len, 3))
    healthy_test = rng.normal(0.0, 0.015, size=(20, seq_len, 3))
    fault_50dps = healthy_test.copy()
    fault_50dps[:, WARMUP_STEPS + 20 :, 0] += 50.0  # Massive 50 dps bias step

    glrt = SlidingWindowGLRT(window=12, shrinkage=0.05).fit(healthy_train)
    s_val = glrt.score_batch(healthy_val)
    thr = calibrate_threshold_for_far(s_val[:, WARMUP_STEPS:], target_far_pct=1.0)

    s_healthy = glrt.score_batch(healthy_test)[:, WARMUP_STEPS:]
    far_pct = 100.0 * float(np.mean(s_healthy > thr))
    assert far_pct <= 5.0, f"0-fault healthy stream FAR too high: {far_pct:.2f}%"

    s_fault = glrt.score_batch(fault_50dps)[:, WARMUP_STEPS + 25 :]
    det_rate = float(np.mean(s_fault > thr))
    assert det_rate == 1.0, f"50 dps bias step not detected reliably: det_rate={det_rate:.4f}"

    # Verify Q7.8 feature quantization preserves massive 50 dps saturation cleanly
    x_phys = np.zeros((C_IN, seq_len), dtype=np.float64)
    x_phys[0, WARMUP_STEPS + 20 :] = 50.0
    x_q8 = quantize_features_q8(x_phys)
    assert x_q8.dtype == np.int16
    assert np.all(x_q8[0, WARMUP_STEPS + 20 :] > 0)
    assert ACT_SCALE == 256.0


# ============================================================================
# Pillar 3: T5 1-Hour Endurance CI Gate Falsification
# ============================================================================


def _indep_schuler_period_zero_crossings(t_s: np.ndarray, sig: np.ndarray) -> float:
    """First-principles period check from linear-interpolated zero crossings of a half-cycle."""
    crossings: list[float] = []
    for i in range(len(sig) - 1):
        if sig[i] == 0.0:
            crossings.append(float(t_s[i]))
        elif (sig[i] < 0.0 < sig[i + 1]) or (sig[i] > 0.0 > sig[i + 1]):
            frac = -float(sig[i]) / float(sig[i + 1] - sig[i])
            crossings.append(float(t_s[i] + frac * (t_s[i + 1] - t_s[i])))
    assert len(crossings) >= 2, f"Need >=2 zero crossings to estimate period, got {len(crossings)}"
    # Consecutive zero crossings are separated by T_S / 2
    half_periods = np.diff(crossings)
    return float(2.0 * np.median(half_periods))


def test_t5_first_principles_schuler_and_earth_rate() -> None:
    """Independently derive T_S = 2*pi*sqrt(R/g) and Omega_N = Omega_E*cos(37.4 deg)."""
    r_earth = 6_371_000.0
    g0 = 9.80665
    omega_e = 7.292115e-5
    lat_rad = math.radians(37.4)

    t_s_exact = 2.0 * math.pi * math.sqrt(r_earth / g0)  # 5064.3456 s
    omega_n_exact = omega_e * math.cos(lat_rad)
    omega_d_exact = -omega_e * math.sin(lat_rad)

    assert math.isclose(t_s_exact, 5064.3456, abs_tol=0.01)
    assert math.isclose(SCHULER_PERIOD_S, t_s_exact, rel_tol=1e-9)
    assert math.isclose(OMEGA_EARTH_RADS, omega_e, rel_tol=1e-9)
    assert math.isclose(LATITUDE_DEG, 37.4, abs_tol=1e-9)
    assert math.isclose(OMEGA_N_RADS, omega_n_exact, rel_tol=1e-9)
    assert math.isclose(OMEGA_D_RADS, omega_d_exact, rel_tol=1e-9)

    # Zero-noise unaided Schuler oscillation over 3,600 s (10 Hz)
    t_s = np.arange(0.0, 3600.0, 1.0 / DEFAULT_FS_NAV_HZ, dtype=np.float64)
    zeros = np.zeros_like(t_s)
    # Start with pure velocity offset so vel_err(t) = v0 * cos(w_S * t) crosses zero twice in 3600 s!
    # Wait: cos(w_S*t) crosses zero at T_S/4 ~= 1265.8 s and 3*T_S/4 ~= 3797.3 s (> 3600 s).
    # With init_tilt_rad != 0 and v0 = 0: vel_err(t) = -(g/w_S)*theta0*sin(w_S*t) crosses 0 at 0 and T_S/2 = 2531.5 s.
    sch = simulate_schuler_loop(t_s, zeros, init_tilt_rad=3.5e-4, init_vel_err_mps=0.0)
    vel = sch["vel_err_mps"]
    tilt = sch["tilt_err_rad"]

    # Independent zero-crossing period check over 3,600 s (skip t=0 exact zero by starting search at index 1)
    p_zc = _indep_schuler_period_zero_crossings(t_s, vel)
    err_zc_pct = 100.0 * abs(p_zc - t_s_exact) / t_s_exact
    assert err_zc_pct <= 2.0, f"Zero-crossing Schuler period {p_zc:.2f} s vs {t_s_exact:.2f} s ({err_zc_pct:.3f}%)"

    # Also cross-check module's sinusoid fitter
    p_fit = estimate_schuler_period_s(t_s, vel)
    assert 100.0 * abs(p_fit - t_s_exact) / t_s_exact <= 2.0

    # Independent Hamiltonian energy conservation (no secular energy blowup over 3,600 s!)
    energy_indep = 0.5 * vel**2 + 0.5 * g0 * r_earth * tilt**2
    e0 = float(energy_indep[0])
    rel_energy_drift = float(np.max(np.abs(energy_indep - e0)) / e0)
    assert rel_energy_drift < 1e-6, f"Secular energy drift detected: {rel_energy_drift:.3e}"

    # Zero-noise gyrocompassing sanity: must converge tightly to true North
    t_gc = np.arange(0.0, 900.0, 1.0 / DEFAULT_FS_NAV_HZ, dtype=np.float64)
    gc = simulate_gyrocompass_phase(t_gc, np.zeros((len(t_gc), 3), dtype=np.float64))
    assert gc["heading_ss_err_deg"] < 0.05


def test_t5_negative_falsification_bias_spike_and_tcn_off() -> None:
    """CI gate MUST pass nominally and MUST fail with exact sub-gate flipped on regressions."""
    nom = run_ci_endurance_mission(mock=True, inject_fault="none", seed=20261221)
    assert nom["passed"] is True, f"Nominal mock mission unexpectedly failed: {nom['gates']}"
    assert all(g["passed"] is True for g in nom["gates"].values())

    bad_bias = run_ci_endurance_mission(mock=True, inject_fault="bias_spike", seed=20261221)
    assert bad_bias["passed"] is False, "CI gate failed to reject inject_fault='bias_spike'!"
    assert bad_bias["gates"]["heading_error_deg"]["passed"] is False, (
        f"Expected heading_error_deg gate to fail on bias_spike, got {bad_bias['gates']}"
    )

    bad_tcn = run_ci_endurance_mission(mock=True, inject_fault="tcn_off", seed=20261221)
    assert bad_tcn["passed"] is False, "CI gate failed to reject inject_fault='tcn_off'!"
    assert bad_tcn["gates"]["tcn_hysteresis_cancel_pct"]["passed"] is False, (
        f"Expected tcn_hysteresis_cancel_pct gate to fail on tcn_off, got {bad_tcn['gates']}"
    )
    # tcn_off should drive cancellation to ~0%, NOT falsely affect wall time
    assert float(bad_tcn["gates"]["tcn_hysteresis_cancel_pct"]["value"]) < 5.0
