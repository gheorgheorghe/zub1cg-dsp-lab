"""Unit & integration tests for the split host/hootl backend, trained AI-IMU CNN adapter & keyboard shortcuts."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from host.generate_hil_imu_csvs import G0, TIERS, build_automotive_truth
from host.hootl import (
    AI_IMU_MODEL_SPEC,
    HardwareDriverMixin,
    LiveIMUServerState,
    StreamingNavFilter,
    TrainedAIIMUCovarianceAdapter,
    build_chunk_telemetry,
)
from host.hootl.ai_imu_adapter import WEIGHTS_PATH
from host.hootl.engine import LiveIMUServerState as EngineState
from host.hootl.hw_driver import (
    CTRL_PL_TCN_EN,
    STAGE1_V4_VERSION,
    _s32_from_u32,
)
from host.hootl.scenarios import G_MOON
from host.hootl.state import (
    CTRL_PL_TCN_EN as STATE_CTRL_PL_TCN_EN,
    STAGE1_V4_VERSION as STATE_V4_VERSION,
    LiveIMUServerState as StateFacadeClass,
    _s32_from_u32 as state_s32,
)
from host.hootl.telemetry import _rot_to_rph
from model.mems_gyro_model import DEG2RAD


def test_backend_split_modules_and_facade_exports() -> None:
    """Verify state.py is a clean backwards-compatible facade over hw_driver, engine, and telemetry."""
    assert StateFacadeClass is EngineState
    assert StateFacadeClass is LiveIMUServerState
    assert issubclass(LiveIMUServerState, HardwareDriverMixin)
    assert STATE_V4_VERSION == STAGE1_V4_VERSION == 0x5A550104
    assert STATE_CTRL_PL_TCN_EN == CTRL_PL_TCN_EN == (1 << 15)
    assert state_s32(0xFFFFFFFF) == _s32_from_u32(0xFFFFFFFF) == -1
    assert callable(build_chunk_telemetry)

    # Verify _rot_to_rph identity frame (East=+X -> heading 90 deg, roll=0, pitch=0)
    r_d, p_d, h_d = _rot_to_rph(np.eye(3, dtype=np.float64))
    assert abs(r_d) < 1e-9
    assert abs(p_d) < 1e-9
    assert abs(h_d - 90.0) < 1e-9

    # Verify state.py was genuinely slimmed down into a thin re-export shim
    state_lines = (Path(__file__).resolve().parent / "hootl" / "state.py").read_text().splitlines()
    assert len(state_lines) < 60, f"host/hootl/state.py should stay a thin facade, got {len(state_lines)} lines"


def test_trained_ai_imu_adapter_regimes_and_rewind_parity() -> None:
    """Verify pure-NumPy CausalAIIMUAdapterNet discriminates static/lunar/orbital vs. vibration & rewinds bit-exactly."""
    assert WEIGHTS_PATH.is_file(), f"Missing exported NumPy weights at {WEIGHTS_PATH}"
    assert AI_IMU_MODEL_SPEC["n_params"] == 83_429

    # 1. Static / hover / microgravity regimes must stay calm (q~1, r~1, high p_zupt)
    for g_ref, f_vec in [
        (G0, np.array([0.0, 0.0, G0])),
        (G_MOON, np.array([0.0, 0.0, G_MOON])),
        (0.0, np.array([0.0, 0.0, 0.0])),
    ]:
        net = TrainedAIIMUCovarianceAdapter(head_stride=1)
        out = {}
        for _ in range(12):
            out = net.step(f_vec, np.zeros(3), g_ref=g_ref)
        assert out["q_acc_mult"] < 1.25
        assert out["q_gyr_mult"] < 1.25
        assert out["r_nhc_mult"] < 1.25
        assert out["p_zupt"] > 0.90

    # 2. High-vibration / angular shock regime must strongly inflate Q & R_grav and drop p_zupt -> 0
    rng = np.random.default_rng(2026)
    net = TrainedAIIMUCovarianceAdapter(head_stride=1)
    q_acc_vals, q_gyr_vals, r_nhc_vals, r_grav_vals, pz_vals = [], [], [], [], []
    snap_mid = None
    for k in range(100):
        f_k = np.array([0.0, 0.0, G0]) + rng.normal(0.0, 6.0, 3)
        w_k = rng.normal(0.0, 0.9, 3)
        out = net.step(f_k, w_k, g_ref=G0)
        if k == 49:
            snap_mid = net.snapshot_state()
        if k >= 50:
            q_acc_vals.append(out["q_acc_mult"])
            q_gyr_vals.append(out["q_gyr_mult"])
            r_nhc_vals.append(out["r_nhc_mult"])
            r_grav_vals.append(out["r_grav_mult"])
            pz_vals.append(out["p_zupt"])
    assert float(np.mean(q_acc_vals)) > 10.0
    assert float(np.mean(q_gyr_vals)) > 15.0
    assert float(np.mean(r_nhc_vals)) > 1.3
    assert float(np.mean(r_grav_vals)) > 20.0
    assert float(np.mean(pz_vals)) < 0.05

    # 3. Rewind snapshot/restore bit-exact determinism
    assert snap_mid is not None
    f_probe = np.array([1.2, -0.8, G0 + 2.5])
    w_probe = np.array([0.1, -0.2, 0.3])
    net.restore_state(snap_mid)
    out_a = net.step(f_probe, w_probe, g_ref=G0)
    net.restore_state(snap_mid)
    out_b = net.step(f_probe, w_probe, g_ref=G0)
    assert out_a == out_b


def test_trained_ai_imu_latency_and_tunnel_vib_accuracy() -> None:
    """Verify pure-NumPy CNN step latency and tunnel+vibration RMSE/NEES improvement vs fixed ESKF."""
    # Speed benchmark (200 steps @ stride=5 matching R5F 20 Hz head cadence)
    net = TrainedAIIMUCovarianceAdapter(head_stride=5)
    f_s = np.array([0.4, -0.2, G0 + 0.3], dtype=np.float64)
    w_s = np.array([0.02, -0.01, 0.08], dtype=np.float64)
    # Warm up
    net.step(f_s, w_s)
    t0 = time.perf_counter()
    for _ in range(200):
        net.step(f_s, w_s)
    us_per_step = (time.perf_counter() - t0) * 1e6 / 200.0
    is_traced = (sys.gettrace() is not None) or ("coverage" in sys.modules) or bool(os.environ.get("CI"))
    # Uninstrumented runs in ~40 us/step (<500 us); under pytest --cov on 2-vCPU CI allow <5000 us (<5 ms < 10 ms RT)
    budget_us = 5000.0 if is_traced else 500.0
    assert us_per_step < budget_us, f"Trained AI-IMU adapter too slow: {us_per_step:.1f} us/step (budget {budget_us:.0f})"

    # Closed-loop ESKF accuracy & NEES consistency on realistic 1g automotive GNSS tunnel + chassis vibration
    tr = build_automotive_truth(duration_s=900.0, fs_hz=20.0)
    n = int(150.0 * 20.0)
    dt = 1.0 / float(tr["fs_hz"])
    t_arr = tr["t"][:n]
    rng = np.random.default_rng(77)
    tier = TIERS["stage1_v4_selfcal"]
    f_noisy = tr["f_b"][:n].copy() + rng.normal(0.0, tier["accel_noise_mps2"], (n, 3))
    w_noisy = tr["w_b"][:n].copy() + rng.normal(0.0, tier["arw_dps_sqrt_hz"] * DEG2RAD * math.sqrt(20.0), (n, 3))
    vib_mask = (t_arr >= 55.0) & (t_arr <= 90.0)
    f_noisy[vib_mask] += rng.normal(0.0, 5.5, (int(vib_mask.sum()), 3))
    w_noisy[vib_mask] += rng.normal(0.0, 0.30, (int(vib_mask.sum()), 3))
    v_odo = tr["v_b_true"][:n, 0].copy() + rng.normal(0.0, 0.12, n)
    gnss_noise = rng.normal(0.0, 0.45, (n, 3))
    tun_mask = (t_arr >= 40.0) & (t_arr <= 110.0)

    rmses: dict[str, float] = {}
    nees_vib: dict[str, float] = {}
    qa_stats: dict[str, tuple[float, float]] = {}
    for fm in ("eskf_fixed", "eskf_ai"):
        nav = StreamingNavFilter("auto", tr["pos_w"][0], tr["vel_w"][0], tr["R_wb"][0], "stage1_v4_selfcal")
        errs, nees_l, qa_l = [], [], []
        for k in range(n):
            t_cur = float(t_arr[k])
            gnss = None if (40.0 <= t_cur <= 110.0) else (tr["pos_w"][k] + gnss_noise[k])
            res = nav.step(dt, w_noisy[k], f_noisy[k], fm, tier, gnss, float(v_odo[k]), None, False, tr["pos_w"][k])
            errs.append(float(np.linalg.norm(res["p"] - tr["pos_w"][k])))
            nees_l.append(float(res["nees_3d"]))
            qa_l.append(float(res["q_acc_mult"]))
            if fm == "eskf_ai":
                assert res["ai_model"] == "CausalAIIMUAdapterNet"
        rmses[fm] = float(np.sqrt(np.mean(np.array(errs)[tun_mask] ** 2)))
        nees_vib[fm] = float(np.median(np.array(nees_l)[vib_mask]))
        qa_a = np.array(qa_l)
        qa_stats[fm] = (float(np.mean(qa_a[~vib_mask])), float(np.mean(qa_a[vib_mask])))

    assert rmses["eskf_ai"] < rmses["eskf_fixed"], (
        f"Expected trained AI-IMU ESKF ({rmses['eskf_ai']:.1f} m) to beat fixed ESKF ({rmses['eskf_fixed']:.1f} m)"
    )
    assert nees_vib["eskf_ai"] < 0.4 * nees_vib["eskf_fixed"], (
        f"Expected AI-IMU NEES ({nees_vib['eskf_ai']:.1f}) to be >2.5x better calibrated than fixed ({nees_vib['eskf_fixed']:.1f})"
    )
    q_quiet, q_vib = qa_stats["eskf_ai"]
    assert q_quiet < 2.0 and q_vib > 4.0 * q_quiet, f"Expected calm quiet ({q_quiet:.2f}x) vs sharp vib ({q_vib:.2f}x)"


def test_keyboard_shortcut_bar_and_ai_kpi_web_hooks() -> None:
    """Verify keyboard shortcut bar HTML/CSS/JS hooks and trained AI-IMU KPI readouts exist cleanly."""
    web_dir = Path(__file__).resolve().parent / "web"
    html_txt = (web_dir / "imu_live.html").read_text(encoding="utf-8")
    css_txt = (web_dir / "imu_live.css").read_text(encoding="utf-8")
    js_3d = (web_dir / "js" / "plots_3d_flight.js").read_text(encoding="utf-8")
    js_main = (web_dir / "js" / "plots_main.js").read_text(encoding="utf-8")

    for tok in ("kbdShortcutBar", "kbdTabs", "kbdSpace", "kbdRewind", "kbdAll", "kbdTheme"):
        assert tok in html_txt, f"Missing keyboard shortcut HTML hook: {tok}"
    assert ".kbd-bar" in css_txt and ".kbd-hint.kbd-hit" in css_txt
    for tok in ("window.addEventListener('keydown'", "setWorkspaceTab('telemetry')", "_flashKbdHint", "e.code === 'Space'"):
        assert tok in js_3d, f"Missing keyboard shortcut JS handler: {tok}"
    assert "CausalAIIMUAdapterNet" in js_main
    assert "q_acc_mult" in js_main


@pytest.mark.parametrize("key", ["q_acc_mult", "q_gyr_mult", "r_nhc_mult", "r_grav_mult", "ai_p_zupt", "ai_adapter_model"])
def test_telemetry_exposes_trained_ai_imu_kpi_fields(key: str) -> None:
    """Smoke check that telemetry.py serializes all 5 trained AI-IMU CNN outputs + model name."""
    tlm_txt = (Path(__file__).resolve().parent / "hootl" / "telemetry.py").read_text(encoding="utf-8")
    assert f'"{key}"' in tlm_txt
