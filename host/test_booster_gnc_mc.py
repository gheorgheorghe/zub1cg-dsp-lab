"""Unit, physics, and strict anti-cheat regression tests for Design 4 Booster RTLS GNC."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from host.gnc_closed_loop import (
    AeroGridfinTVCPlant,
    BOOSTER_BLACKOUT_END_NOM_S,
    BOOSTER_BLACKOUT_START_S,
    CascadedBendingNotch,
    DEG2RAD,
    InnovationClampedNavFilter,
    booster_vib_grms_at,
    build_booster_rtls_aero_truth,
)
from host.imu_live_web import _build_effective_tier_cfg
from host.run_booster_gnc_mc_silicon import run_booster_regime

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_anti_cheat_filter_and_plant_signatures() -> None:
    """InnovationClampedNavFilter.step() must never accept ground-truth state parameters."""
    sig_nav = inspect.signature(InnovationClampedNavFilter.step)
    forbidden = {"p_true", "v_true", "R_true", "w_true", "plant"}
    assert forbidden.isdisjoint(sig_nav.parameters.keys())

    # Verify AeroGridfinTVCPlant control commands depend ONLY on estimated state (p_hat, v_hat, R_hat, w_hat)
    truth = build_booster_rtls_aero_truth(duration_s=300.0, fs_hz=10.0)
    k = 2600  # terminal hover-slam phase
    p1 = AeroGridfinTVCPlant(truth, k0=k)
    p2 = AeroGridfinTVCPlant(truth, k0=k)
    # Perturb ONLY true plant position slightly inside p2; feed IDENTICAL estimated state to both
    p2.p = p2.p + np.array([150.0, -90.0, 20.0], dtype=np.float64)
    p_hat = truth["pos_w"][k].copy()
    v_hat = truth["vel_w"][k].copy()
    R_hat = truth["R_wb"][k].copy()
    w_hat = truth["w_b"][k].copy()
    p1.step(0.1, truth["pos_w"][k], truth["vel_w"][k], truth["acc_w"][k], truth["R_wb"][k], truth["w_b"][k],
            p_hat, v_hat, R_hat, w_hat, float(truth["t"][k]), 300.0)
    p2.step(0.1, truth["pos_w"][k], truth["vel_w"][k], truth["acc_w"][k], truth["R_wb"][k], truth["w_b"][k],
            p_hat, v_hat, R_hat, w_hat, float(truth["t"][k]), 300.0)
    assert p1.throttle_pct == pytest.approx(p2.throttle_pct, abs=1e-9)
    assert p1.tvc_gimbal_deg == pytest.approx(p2.tvc_gimbal_deg, abs=1e-9)
    assert p1.fin_defl_deg == pytest.approx(p2.fin_defl_deg, abs=1e-9)


def test_aero_gridfin_zero_burn_glide_and_blending() -> None:
    """Design 4 must execute extended zero-propellant grid-fin glide and smooth C1 TVC handoff."""
    truth = build_booster_rtls_aero_truth(duration_s=300.0, fs_hz=10.0)
    eff, _ = _build_effective_tier_cfg("stage1_v4_selfcal", {})
    plant = AeroGridfinTVCPlant(truth, k0=0, aero_glide_enabled=True)
    nav = InnovationClampedNavFilter(truth["pos_w"][0], truth["vel_w"][0], truth["R_wb"][0], "stage1_v4_selfcal")
    p_hat, v_hat, R_hat, w_hat = nav.p.copy(), nav.v.copy(), nav.R.copy(), plant.w.copy()

    glide_throttles: list[float] = []
    blend_steps = 0
    for k in range(len(truth["t"])):
        tk = float(truth["t"][k])
        w_prev = plant.w.copy()
        plant.step(0.1, truth["pos_w"][k], truth["vel_w"][k], truth["acc_w"][k], truth["R_wb"][k], truth["w_b"][k],
                   p_hat, v_hat, R_hat, w_hat, tk, 300.0)
        if plant.flight_mode == "AERO_GRIDFIN_GLIDE":
            glide_throttles.append(plant.throttle_pct)
        elif plant.flight_mode == "BLENDED_TRANSITION":
            blend_steps += 1
        w_imu = 0.5 * (w_prev + plant.w)
        gnss_ok = (tk < BOOSTER_BLACKOUT_START_S) or (tk > BOOSTER_BLACKOUT_END_NOM_S)
        gnss = plant.p if gnss_ok else None
        agl = plant.p[2] - plant.pad_z
        ns = nav.step(0.1, w_imu, plant.f_b, eff, gnss, float(plant.p[2]) if agl < 3000.0 else None,
                      float(plant.v[2]) if agl < 3000.0 else None, use_innovation_clamp=True)
        p_hat, v_hat, R_hat, w_hat = ns["p"], ns["v"], ns["R"], ns["w_corr"]
        if plant.terminated:
            break

    assert plant.terminated
    assert plant.gridfin_glide_s >= 50.0
    assert len(glide_throttles) > 400
    assert max(glide_throttles) == 0.0  # ZERO propellant burn during aerodynamic glide!
    assert blend_steps > 20
    assert plant.pad_miss_m < 5.0
    assert plant.impact_speed_mps < 2.0
    assert plant.impact_tilt_deg < 4.0
    assert plant.mass_prop > 4000.0


def test_innovation_clamping_suppresses_blackout_step_kick() -> None:
    """Huber/Mahalanobis clamping + annealing must reduce single-step jump vs unclamped re-lock."""
    eff, _ = _build_effective_tier_cfg("stage1_v4_selfcal", {})
    p0 = np.array([0.0, 0.0, 40000.0], dtype=np.float64)
    v0 = np.array([-200.0, 0.0, -500.0], dtype=np.float64)
    R0 = np.eye(3, dtype=np.float64)

    nav_clamped = InnovationClampedNavFilter(p0, v0, R0, "stage1_v4_selfcal")
    nav_raw = InnovationClampedNavFilter(p0, v0, R0, "stage1_v4_selfcal")

    # Simulate 21 steps of blackout so both filters enter blackout state and land on an even GNSS update step
    for _ in range(21):
        nav_clamped.step(0.1, np.zeros(3), np.array([0.0, 0.0, 9.80665]), eff, None, None)
        nav_raw.step(0.1, np.zeros(3), np.array([0.0, 0.0, 9.80665]), eff, None, None)

    # Re-acquire GNSS with a 250 m accumulated plasma-blackout residual
    gnss_jump = nav_clamped.p + np.array([250.0, -120.0, 80.0], dtype=np.float64)
    out_c = nav_clamped.step(0.1, np.zeros(3), np.array([0.0, 0.0, 9.80665]), eff, gnss_jump, None, use_innovation_clamp=True)
    out_r = nav_raw.step(0.1, np.zeros(3), np.array([0.0, 0.0, 9.80665]), eff, gnss_jump, None, use_innovation_clamp=False)

    assert out_c["step_jump_m"] < out_r["step_jump_m"] * 0.4
    assert out_c["clamp_scale"] < 1.0
    assert out_c["d_mahal"] > 3.0


def test_physics_separation_and_vre_windows() -> None:
    """Standardized vibration windows apply and SelfCal strictly beats Consumer MEMS."""
    assert booster_vib_grms_at(120.0) == pytest.approx(5.0)
    assert booster_vib_grms_at(275.0) == pytest.approx(2.5)
    assert booster_vib_grms_at(200.0) < 0.5

    truth = build_booster_rtls_aero_truth(duration_s=300.0, fs_hz=10.0)
    n_steps = len(truth["t"])
    rng = np.random.default_rng(77)
    res_self = rng.normal(0.0, 0.002, size=(2, n_steps, 3))
    res_con = rng.normal(0.15, 0.40, size=(2, n_steps, 3))

    out_self = run_booster_regime(truth, res_self, "stage1_v4_selfcal", 0.15, False, 100, capture_sample=False)
    out_con = run_booster_regime(truth, res_con, "consumer_mems", 12.0, True, 200, capture_sample=False)
    assert out_self["success_pct"] >= 50.0
    assert out_con["success_pct"] == 0.0
    assert out_con["cep50_emp_m"] > 1000.0
    assert out_self["cep50_emp_m"] < 25.0


def test_metrics_manifest_schema_if_present() -> None:
    """Validate committed studies/stage1_v5_booster_rtls_metrics.json schema when generated."""
    mpath = REPO_ROOT / "studies" / "stage1_v5_booster_rtls_metrics.json"
    if not mpath.exists():
        pytest.skip("metrics manifest not yet generated")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    for k in ("design_id", "design_summary", "wall_time_s", "ms_per_step", "peak_rss_mb", "regimes"):
        assert k in data
    req_fields = {
        "n_shots",
        "success_count",
        "success_pct",
        "cep50_emp_m",
        "p95_miss_m",
        "max_miss_m",
        "mean_impact_speed_mps",
        "mean_impact_tilt_deg",
        "mean_prop_rem_kg",
        "mean_peak_att_err_deg",
    }
    for rname in ("selfcal_nominal_gnss", "selfcal_gnss_denied_vib", "tactical_uncal_vib", "consumer_mems_vib"):
        assert rname in data["regimes"]
        assert req_fields.issubset(data["regimes"][rname].keys())
        assert data["regimes"][rname]["n_shots"] == 20


def test_cascaded_bending_notch_bode_rejection_and_phase_margin() -> None:
    """Cascaded 14.2/23.8 Hz RBJ notch must attenuate both bending modes >25 dB with <2.5 deg lag at 0.5 Hz."""
    notch = CascadedBendingNotch(fs_hz=100.0, freqs_hz=(14.2, 23.8), q_factors=(4.0, 4.5))
    mag_db, phase_deg = notch.bode(np.array([0.5, 14.2, 23.8], dtype=np.float64))
    assert abs(float(mag_db[0])) < 0.15
    assert abs(float(phase_deg[0])) < 2.5
    assert float(mag_db[1]) < -25.0
    assert float(mag_db[2]) < -25.0


def test_flexible_airframe_notch_suppresses_tvc_chatter_and_lands_safely() -> None:
    """Flexible-airframe cascaded notch must attenuate structural flex rates >18 dB and cut TVC chatter."""
    truth = build_booster_rtls_aero_truth(duration_s=300.0, fs_hz=10.0)
    n_steps = len(truth["t"])
    rng = np.random.default_rng(99)
    res_self = rng.normal(0.0, 0.002, size=(2, n_steps, 3))

    out_on = run_booster_regime(
        truth,
        res_self,
        "stage1_v4_selfcal",
        0.15,
        False,
        500,
        capture_sample=False,
        enable_flex_dynamics=True,
        enable_bending_notch=True,
    )
    out_off = run_booster_regime(
        truth,
        res_self,
        "stage1_v4_selfcal",
        0.15,
        False,
        500,
        capture_sample=False,
        enable_flex_dynamics=True,
        enable_bending_notch=False,
    )
    assert out_on["success_count"] == 2
    assert out_on["cep50_emp_m"] < 5.0
    assert out_on["mean_notch_rej_db"] < -18.0
    assert out_on["mean_tvc_chatter_rms_deg_s"] < out_off["mean_tvc_chatter_rms_deg_s"] * 0.5
