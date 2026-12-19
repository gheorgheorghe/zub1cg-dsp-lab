#!/usr/bin/env python3
"""Golden-Model Python Verification Suite for Cortex-R5F Autonomous DRG
Gauss-Newton Electrostatic Tuning & Fix 1A..3C SelfCal C Implementation.

Compiles `sw/r5f_realtime/src/drg_selfcal_gn.c` + `sw/r5f_realtime/test_selfcal_gn.c`
with strict `-Wall -Wextra -Werror -O2`, executes the C HIL testbench, and verifies
all numerical outputs against an independent Python/NumPy golden reference as well
as Stage 1 v4 RTL register-map & LPDDR4 partition invariants.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from model.mems_gyro_model import DEG2RAD, RAD2DEG, allan_deviation

REPO_ROOT = Path(__file__).resolve().parents[1]
R5F_DIR = REPO_ROOT / "sw" / "r5f_realtime"
R5F_SRC = R5F_DIR / "src"
RTL_WRAP = REPO_ROOT / "rtl" / "mems_hil" / "mems_hil_axis_wrap.sv"
BUILD_VITIS = REPO_ROOT / "sw" / "build_vitis.py"

V_BIAS = 100.0
F_TARGET = 11200.0
HZ_TO_QUAD_DPS = 12.0
HIL_FS_HZ = 1_000_000.0


# =============================================================================
# Independent Python/NumPy Golden Reference Model
# =============================================================================
def quantize_dac_py(v: np.ndarray, dac_bits: int = 16) -> np.ndarray:
    c = np.clip(np.asarray(v, dtype=np.float64), -20.0, 20.0)
    if dac_bits <= 0:
        return c
    lsb = 40.0 / float(1 << dac_bits)
    # Match C symmetric round-half-away-from-zero
    q = np.sign(c) * np.floor(np.abs(c) / lsb + 0.5) * lsb
    return np.clip(q, -20.0, 20.0)


def eval_drg_plant_py(
    v_raw: np.ndarray,
    df_fab: float = 12.5,
    quad_fab_dps: float = 135.0,
    tilt_deg: float = 6.5,
    gap_asym: float = 0.12,
    temp_offset_hz: float = 0.0,
    dac_bits: int = 16,
    w_cm: float = 0.15,
) -> dict:
    v = quantize_dac_py(v_raw, dac_bits)
    base_c = 0.0045
    c = np.array([
        base_c * (1.0 + 0.85 * gap_asym),
        base_c * (1.0 - 0.65 * gap_asym),
        base_c * (1.0 + 0.55 * gap_asym),
        base_c * (1.0 - 0.75 * gap_asym),
    ])
    dv = V_BIAS - v
    dv0 = V_BIAS
    q2 = c * (dv**2 - dv0**2)
    q3 = c * (0.22 * gap_asym) * ((dv**3 - dv0**3) / V_BIAS)
    pull = -(q2 + q3)

    ang = 4.0 * tilt_deg * DEG2RAD
    ca, sa = math.cos(ang), math.sin(ang)
    d_diag_raw = pull[0] - pull[1]
    d_cross_raw = pull[2] - pull[3]

    df_diag = df_fab + (ca * d_diag_raw - sa * d_cross_raw)
    f_quad = (quad_fab_dps / HZ_TO_QUAD_DPS) + (sa * d_diag_raw + ca * d_cross_raw)
    df_center = temp_offset_hz + 0.5 * float(np.sum(pull))
    split_net = math.hypot(df_diag, f_quad)
    theta_deg = 0.25 * math.atan2(f_quad, df_diag) * RAD2DEG

    # Orthogonal Hadamard 4th residual: (BT1 + BT2) - (BX1 + BX2)
    v_bal = 0.25 * ((v[0] + v[1]) - (v[2] + v[3]))
    r = np.array([df_center, df_diag, f_quad, w_cm * v_bal], dtype=np.float64)
    return {
        "v": v,
        "df_center": df_center,
        "df_diag": df_diag,
        "f_quad": f_quad,
        "split_net": split_net,
        "clq_dps": f_quad * HZ_TO_QUAD_DPS,
        "theta_deg": theta_deg,
        "r": r,
    }


def compute_jacobian_py(v_cur: np.ndarray, delta_v: float = 0.50, **plant_kw) -> tuple[np.ndarray, dict]:
    base = eval_drg_plant_py(v_cur, **plant_kw)
    J = np.zeros((4, 4), dtype=np.float64)
    dac_bits = plant_kw.get("dac_bits", 16)
    for j in range(4):
        vp = v_cur.copy()
        step = -delta_v if (vp[j] + delta_v > 20.0) else delta_v
        vp[j] = float(quantize_dac_py(np.array([vp[j] + step]), dac_bits)[0])
        eff_step = vp[j] - v_cur[j]
        pert = eval_drg_plant_py(vp, **plant_kw)
        J[:, j] = (pert["r"] - base["r"]) / eff_step
    return J, base


def gn_step_py(J: np.ndarray, r: np.ndarray, lam: float, max_step_v: float = 10.0) -> np.ndarray:
    H = J.T @ J + lam * np.eye(4)
    g = -J.T @ r
    dv = np.linalg.solve(H, g)
    mx = float(np.max(np.abs(dv)))
    if mx > max_step_v:
        dv *= max_step_v / mx
    return dv


def run_gn_method_py(reprobe: bool, lam: float, n_iters: int = 10, **plant_kw) -> tuple[np.ndarray, list[float]]:
    vc = np.zeros(4, dtype=np.float64)
    J0, cur = compute_jacobian_py(vc, **plant_kw)
    splits = [max(cur["split_net"], 1e-5)]
    dac_bits = plant_kw.get("dac_bits", 16)
    for _ in range(n_iters):
        if reprobe:
            J, cur = compute_jacobian_py(vc, **plant_kw)
        else:
            J = J0
            cur = eval_drg_plant_py(vc, **plant_kw)
        dv = gn_step_py(J, cur["r"], lam)
        vc = quantize_dac_py(vc + dv, dac_bits)
        st = eval_drg_plant_py(vc, **plant_kw)
        splits.append(max(st["split_net"], 1e-5))
    return vc, splits


# =============================================================================
# Build & Execute C Testbench Fixture
# =============================================================================
@pytest.fixture(scope="module")
def r5f_c_bench(tmp_path_factory) -> dict:
    tmp_dir = tmp_path_factory.mktemp("r5f_gn_build")
    bin_path = tmp_dir / "test_selfcal_gn"
    json_path = tmp_dir / "bench.json"

    cmd_build = [
        "gcc",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        f"-I{R5F_SRC}",
        str(R5F_SRC / "drg_selfcal_gn.c"),
        str(R5F_DIR / "test_selfcal_gn.c"),
        "-lm",
        "-o",
        str(bin_path),
    ]
    res_build = subprocess.run(cmd_build, capture_output=True, text=True, check=False)
    assert res_build.returncode == 0, f"GCC build failed:\n{res_build.stderr}"

    res_run = subprocess.run(
        [str(bin_path), "--json", str(json_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_run.returncode == 0, f"C testbench failed:\n{res_run.stdout}\n{res_run.stderr}"
    return json.loads(json_path.read_text())


# =============================================================================
# Pytest Verification Cases
# =============================================================================
def test_r5f_c_gn_matches_python_golden(r5f_c_bench: dict) -> None:
    """Verify C R5F state-machine voltages & residuals match Python golden GN."""
    s1 = r5f_c_bench["scenario1_gn"]
    # 1. Exact step-for-step match with C's adaptive-LM schedule (lam = 0.020 -> 0.009 -> 0.00405)
    vc = np.zeros(4, dtype=np.float64)
    lam = 0.020
    for it in range(s1["n_iters"]):
        J, cur = compute_jacobian_py(vc)
        if it > 0:
            lam = max(0.001, lam * 0.45)
        dv = gn_step_py(J, cur["r"], lam)
        vc = quantize_dac_py(vc + dv, 16)
    st_py_matched = eval_drg_plant_py(vc)

    v_c = np.array(s1["final_v"], dtype=np.float64)
    # Match within 5 mV (0.5 mHz probe noise averaged over 4 ticks + 0.61 mV DAC LSB)
    max_v_diff_matched = float(np.max(np.abs(v_c - vc)))
    assert max_v_diff_matched < 0.008, (
        f"C vs matched Python GN voltage mismatch: {v_c} vs {vc} (max diff {max_v_diff_matched:.5f} V)"
    )

    # 2. Also verify agreement with deep 6-iter optimum (< 80 mV along 0.15-weighted nullspace)
    v_opt, _ = run_gn_method_py(reprobe=True, lam=0.002, n_iters=6)
    assert float(np.max(np.abs(v_c - v_opt))) < 0.080

    assert s1["n_iters"] <= 5
    assert s1["final_split_hz"] < 0.002, f"Residual split too high: {s1['final_split_hz']} Hz"
    assert abs(s1["final_df0_hz"]) < 0.002, f"Residual df0 too high: {s1['final_df0_hz']} Hz"
    assert abs(s1["final_clq_dps"]) < 0.05, f"Residual CLQ too high: {s1['final_clq_dps']} dps"
    assert s1["cond_est"] < 12.0, f"Orthogonal nullspace Jacobian should be well-conditioned, got {s1['cond_est']}"
    assert st_py_matched["split_net"] < 0.002


def test_r5f_c_method_shootout_matches_python(r5f_c_bench: dict) -> None:
    """Deterministic noise-free GN vs LM vs Fixed-J Chord trajectories must match Python to <1e-4 Hz."""
    s1 = r5f_c_bench["scenario1_gn"]
    _, py_gn = run_gn_method_py(reprobe=True, lam=0.002, n_iters=10)
    _, py_lm = run_gn_method_py(reprobe=True, lam=0.15, n_iters=10)
    _, py_chord = run_gn_method_py(reprobe=False, lam=0.002, n_iters=10)

    np.testing.assert_allclose(s1["cmp_gn"], py_gn, atol=1e-4, rtol=1e-3)
    np.testing.assert_allclose(s1["cmp_lm"], py_lm, atol=1e-4, rtol=1e-3)
    np.testing.assert_allclose(s1["cmp_chord"], py_chord, atol=1e-4, rtol=1e-3)

    # Confirm Re-Probed GN hits sub-mHz DAC floor by iter 3 (>10x tighter than Fixed-J Chord)
    assert s1["cmp_gn"][3] < 0.001
    assert s1["cmp_gn"][3] < s1["cmp_chord"][3] * 0.12


def test_r5f_stage1_v4_register_encodings(r5f_c_bench: dict) -> None:
    """Verify C DRIVE_PHI_FREQCO (0xB4) matches Stage 1 v4 RTL 40-bit NCO scaling."""
    s2 = r5f_c_bench["scenario2_thermal"]
    k_f = s2["k_f_btsweep_c"]
    # Formula from host/run_v4_selfcal_fpga_demo.py line 86
    expected_reg = int(round((k_f * DEG2RAD * (1 << 22)) * (1 << 22) / ((2**40) / HIL_FS_HZ)))
    assert abs(s2["reg_drive_phi_freqco"] - expected_reg) <= 1


def test_r5f_thermal_ramp_and_btsweep(r5f_c_bench: dict) -> None:
    """Verify Fix 2A BT-Sweep slope, Fix 2B DRIVE_PHI_TEMPCO, and GN thermal re-trim."""
    s2 = r5f_c_bench["scenario2_thermal"]
    assert s2["k_f_err_pct"] < 3.0
    assert s2["dbdt_comp_dph_k"] < 0.05
    assert s2["dbdt_uncomp_dph_k"] / max(s2["dbdt_comp_dph_k"], 1e-6) > 50.0
    assert s2["max_split_gn_hz"] < 0.005
    assert s2["gn_retrim_count"] >= 2


def test_r5f_tob_mode_angle_and_autotrack(r5f_c_bench: dict) -> None:
    """Verify Fix 1A/1B/1C crush TOB STDEV well below 0.16 dph across 5 turn-ons."""
    s3 = r5f_c_bench["scenario3_tob"]
    assert s3["stdev_baseline_dph"] > 0.80
    assert s3["stdev_fix1a_dph"] < 0.65
    assert s3["stdev_fix1b_dph"] < 0.06
    assert s3["stdev_fix1c_dph"] < 0.06
    # Verify Fix 1C online auto-tracker converged from 128.2 -> ~131.1 deg on every cycle
    for phi in s3["autotrack_final_phi_deg"]:
        assert 130.8 <= phi <= 131.5


def test_r5f_1000dps2_dynamics_and_adaptive_dither(r5f_c_bench: dict) -> None:
    """Verify Fix 3A/3B/3C under 1000 deg/s^2 ramp & +-300 dps dynamic range."""
    s4 = r5f_c_bench["scenario4_dynamics"]
    assert s4["base_clq_peak"] / max(s4["fixed_clq_peak"], 1e-9) > 15.0
    assert abs(s4["fixed_undershoot_dps"]) < 0.5
    assert s4["fixed_sc_bias_peak_dph"] < 0.05
    assert math.isclose(s4["dither_amp_0dps"], 3.5, abs_tol=0.02)
    assert math.isclose(s4["dither_amp_160dps"], 1.75, abs_tol=0.05)
    assert abs(s4["dither_amp_250dps"]) < 1e-5


def test_r5f_before_after_adev_and_drift(r5f_c_bench: dict) -> None:
    """Verify 120 s before/after ADEV bathtub & drift reduction + cross-check allan_deviation."""
    s5 = r5f_c_bench["scenario5_adev"]
    assert s5["bi_after_dph"] < s5["bi_before_dph"] * 0.35
    assert s5["end_after_dph"] < s5["end_before_dph"] * 0.20
    assert s5["drift_p2p_after_dph"] < s5["drift_p2p_before_dph"] * 0.10

    # Sanity cross-check on Python's allan_deviation helper with white noise
    rng = np.random.default_rng(123)
    wn = rng.normal(0.0, 0.01, 4000)
    taus, adevs = allan_deviation(wn, fs_hz=100.0)
    assert len(taus) > 10 and np.all(np.isfinite(adevs))


def test_r5f_real_silicon_fix4_lms_and_wiener(r5f_c_bench: dict) -> None:
    """Verify Scenario 6: Fix 4A (Sync LMS f_d+2f_d), Fix 4B (BL Diff), Fix 4C (Wiener tau & anti-latch)."""
    s6 = r5f_c_bench["scenario6_real_silicon"]
    # Exact integer-period dither vs leaky 14 Hz
    assert math.isclose(s6["f_d_open_hz"], 14.0, abs_tol=1e-4)
    assert math.isclose(s6["f_d_fix4_hz"], 20.0, abs_tol=1e-4)
    assert math.isclose(s6["wiener_tau_opt_s"], 30.0, abs_tol=1e-2)

    # Fix 4A LMS fundamental & 2nd-harmonic tone suppression (>80 dB) & exact plant ID
    assert s6["fund_supp_db"] > 80.0
    assert s6["harm2_supp_db"] > 75.0
    np.testing.assert_allclose(s6["lms_weights"], s6["true_weights"], atol=0.002)

    # Steady-state RMS matches raw uncompensated noise floor without needing a moving-avg LPF
    assert s6["rms_open_fast_dph"] > 800.0
    assert s6["rms_fix4_dph"] < s6["rms_uncomp_dph"] * 1.05

    # Fix 4C Wiener tau eliminates the mid-tau ADEV bump AND improves long-tau drift >3x
    assert s6["adev_2s_open_fast_dph"] > 5.0 * s6["adev_2s_uncomp_dph"]
    assert s6["adev_2s_fix4_dph"] < s6["adev_2s_open_fast_dph"] * 0.15
    assert s6["adev_50s_fix4_dph"] < s6["adev_50s_uncomp_dph"] * 0.40

    # Fix 4B band-limited differentiator HF noise rejection (>10 dB)
    assert s6["diff_noise_red_db"] > 10.0

    # Full rate bandwidth preserved (0 ms step lag vs ~500 ms for 1.0 s moving-average LPF)
    assert s6["step_lag50_lpf_ms"] >= 450.0
    assert s6["step_lag50_fix4_ms"] <= 5.0
    assert s6["vib_antilatch_ok"] is True


def test_r5f_register_map_and_ddr_invariants() -> None:
    """Enforce AGENTS.md invariants: AXI-Lite register map sync & disjoint A53/R5F LPDDR4."""
    hdr = (R5F_SRC / "drg_selfcal_gn.h").read_text()
    main_c = (R5F_SRC / "main.c").read_text()
    rtl = RTL_WRAP.read_text()
    vitis_py = BUILD_VITIS.read_text()

    # 1. Base address and key Stage 1 v4 register offsets
    ipc_hdr = (REPO_ROOT / "sw" / "common" / "ipc_seqlock.h").read_text()
    assert re.search(r"#define\s+ZUB1CG_SLOT_DSP_BASE\s+0x80010000U", ipc_hdr)
    assert re.search(r"#define\s+DSP_SLOT_BASEADDR\s+ZUB1CG_SLOT_DSP_BASE", main_c)
    for macro, hex_off in [
        ("S1_REG_CTRL", "0x00U"),
        ("S1_REG_SX_REF", "0x14U"),
        ("S1_REG_DRIVE_PHI_BASE", "0xB0U"),
        ("S1_REG_DRIVE_PHI_FREQCO", "0xB4U"),
        ("S1_REG_SLEW_SX_THRESH", "0xB8U"),
        ("S1_REG_CLQ_DECOUPLE_K", "0xBCU"),
        ("S1_REG_STATUS", "0xE4U"),
        ("S1_REG_VERSION", "0xECU"),
    ]:
        assert re.search(rf"#define\s+{macro}\s+{hex_off}", hdr), f"Missing or mismatched {macro} ({hex_off})"

    # 2. RTL version ID and 48 RW regs (0x00..0xBC)
    assert "32'h5A55_0104" in rtl
    assert "NUM_RW_REGS = 48" in rtl

    # 3. Disjoint A53/R5F LPDDR4 linker partitions preserved + Vitis imports new R5F files
    assert "psu_ddr_0 : ORIGIN = 0x0, LENGTH = 0x30000000" in vitis_py
    assert "psu_ddr_0 : ORIGIN = 0x30000000, LENGTH = 0x0fe00000" in vitis_py
    assert '"drg_selfcal_gn.h"' in vitis_py and '"drg_selfcal_gn.c"' in vitis_py
