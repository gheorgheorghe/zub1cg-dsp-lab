"""Unit and closed-loop verification tests for Pillar 2 Lunar Doppler Flash-LiDAR & HDA."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from host.gnc_closed_loop import DEG2RAD, G_MOON
from host.imu_live_web import build_lunar_lander_truth
from host.lunar_lidar_hda import (
    DopplerFlashLiDAR,
    HazardAvoidanceScanner,
    LunarLidarHDAParams,
    ShackletonHazardDEM,
    compute_hda_map_grid,
    run_lunar_lidar_hda_episode,
)


class AnalyticTiltedPlaneDEM:
    """Exact analytic tilted plane z(x, y) = z0 + sx * x + sy * y for ray-DEM verification."""

    def __init__(self, z0: float, slope_x_deg: float, slope_y_deg: float = 0.0) -> None:
        self.pad_z = float(z0)
        self.sx = math.tan(slope_x_deg * DEG2RAD)
        self.sy = math.tan(slope_y_deg * DEG2RAD)
        n = np.array([-self.sx, -self.sy, 1.0], dtype=np.float64)
        self._n = n / np.linalg.norm(n)

    def height(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        return self.pad_z + self.sx * np.asarray(x) + self.sy * np.asarray(y)

    def z_world(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        return self.height(x, y)

    def normal(self, x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
        arr_x = np.asarray(x)
        if arr_x.ndim == 0:
            return self._n.copy()
        return np.broadcast_to(self._n, arr_x.shape + (3,)).copy()

    def normal_world(self, x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
        return self.normal(x, y)


def test_dem_analytical_gradients_and_nominal_hazard() -> None:
    """Analytical surface normal/gradient matches central finite differences and flags (0,0)."""
    dem = ShackletonHazardDEM(pad_pos=np.array([0.74, 0.37, 1426.5]))
    eps = 1e-5
    for x, y in [(0.0, 0.0), (18.5, -12.0), (-95.0, 22.0), (80.0, 38.0), (42.0, 88.0)]:
        gx, gy = dem.grad(x, y)
        fd_x = (dem.height(x + eps, y) - dem.height(x - eps, y)) / (2.0 * eps)
        fd_y = (dem.height(x, y + eps) - dem.height(x, y - eps)) / (2.0 * eps)
        assert abs(float(gx) - float(fd_x)) < 1e-6
        assert abs(float(gy) - float(fd_y)) < 1e-6
        n = dem.normal(x, y)
        assert abs(float(np.linalg.norm(n)) - 1.0) < 1e-12

    # Nominal landing pad (0, 0) must carry the steep >=18 deg boulder/crater-rim hazard
    assert dem.slope_deg(0.0, 0.0) >= 18.0
    assert dem.is_hazard(0.0, 0.0) is True
    # Safe benches must stay well within HDA slope/roughness tolerances
    assert dem.slope_deg(80.0, 38.0) <= 8.0
    assert dem.roughness(80.0, 38.0) <= 0.35
    assert dem.is_hazard(80.0, 38.0) is False
    # Western Shackleton inner crater wall must exceed 15 deg
    assert dem.slope_deg(-120.0, 0.0) >= 15.0


@pytest.mark.parametrize(
    "slope_x_deg,slope_y_deg,beam_tilt_deg,origin",
    [
        (0.0, 0.0, 15.0, [0.0, 0.0, 400.0]),
        (18.0, 0.0, 15.0, [30.0, -10.0, 620.0]),
        (-12.0, 9.0, 22.0, [-50.0, 40.0, 1250.0]),
        (25.0, -15.0, 10.0, [100.0, 25.0, 1800.0]),
    ],
)
def test_ray_dem_intersection_exact_on_tilted_planes(
    slope_x_deg: float, slope_y_deg: float, beam_tilt_deg: float, origin: list[float]
) -> None:
    """Ray-DEM intersection achieves <1e-4 m exactness against analytic tilted planes."""
    dem = AnalyticTiltedPlaneDEM(z0=120.0, slope_x_deg=slope_x_deg, slope_y_deg=slope_y_deg)
    lidar = DopplerFlashLiDAR(LunarLidarHDAParams(max_incidence_deg=60.0))
    p0 = np.array(origin, dtype=np.float64)
    tilt = beam_tilt_deg * DEG2RAD
    d = np.array([math.sin(tilt), 0.15 * math.sin(tilt), -math.cos(tilt)], dtype=np.float64)
    d /= np.linalg.norm(d)

    # Exact closed-form plane intersection: n . (p0 + s*d - [0, 0, z0]) = 0
    n = dem.normal(0.0, 0.0)
    s_exact = float(np.dot(n, np.array([0.0, 0.0, dem.pad_z]) - p0) / np.dot(n, d))

    ok, s_hit, p_hit, _ = lidar.intersect_beam(p0, d, dem)
    assert ok is True
    assert abs(s_hit - s_exact) < 1e-4
    assert abs(float(p_hit[2] - dem.z_world(p_hit[0], p_hit[1]))) < 1e-4


def test_grazing_incidence_dropout_at_46_vs_44_deg() -> None:
    """Drops beams at 46 deg grazing incidence while keeping valid hits at 44 deg."""
    dem = AnalyticTiltedPlaneDEM(z0=0.0, slope_x_deg=0.0, slope_y_deg=0.0)
    lidar = DopplerFlashLiDAR(LunarLidarHDAParams(max_incidence_deg=45.0, max_range_m=2500.0))
    p0 = np.array([0.0, 0.0, 400.0], dtype=np.float64)

    for inc_target_deg, expected_valid in [(44.0, True), (46.0, False)]:
        ang = inc_target_deg * DEG2RAD
        d = np.array([math.sin(ang), 0.0, -math.cos(ang)], dtype=np.float64)
        ok, s_hit, _, inc_meas = lidar.intersect_beam(p0, d, dem)
        assert abs(inc_meas - inc_target_deg) < 1e-6
        assert math.isfinite(s_hit)
        assert ok is expected_valid

    # Max range dropout test (> 2500 m)
    ok_far, s_far, _, _ = lidar.intersect_beam(
        np.array([0.0, 0.0, 2600.0]), np.array([0.0, 0.0, -1.0]), dem
    )
    assert ok_far is False
    assert not math.isfinite(s_far)


def test_wls_velocity_inversion_exact_and_mahalanobis_rejection() -> None:
    """Noiseless WLS recovers exact v_body (<1e-6 m/s) and rejects >4 sigma outlier beam."""
    prm = LunarLidarHDAParams(sigma_r_m=0.0, sigma_v_mps=0.02, mahalanobis_thresh=4.0, lever_arm_b=(0.3, -0.2, -0.5))
    lidar = DopplerFlashLiDAR(prm)
    dem = AnalyticTiltedPlaneDEM(z0=0.0, slope_x_deg=0.0)
    rng = np.random.default_rng(7)

    R_true = Rotation.from_euler("xyz", [4.5, -3.2, 27.0], degrees=True).as_matrix()
    p_true = np.array([15.0, -22.0, 320.0], dtype=np.float64)
    v_true_w = np.array([-12.4, 7.8, -19.6], dtype=np.float64)
    omega_true_b = np.array([0.05, -0.03, 0.08], dtype=np.float64)

    meas = lidar.measure(p_true, v_true_w, R_true, omega_true_b, dem, rng)
    assert bool(np.all(meas["valid_mask"]))

    # 1. Exact noiseless 3-beam inversion
    inv = lidar.invert_wls(
        ranges_m=meas["true_ranges_m"],
        v_los_mps=meas["true_v_los_mps"],
        valid_mask=meas["valid_mask"],
        R_hat_wb=R_true,
        omega_hat_b=omega_true_b,
    )
    assert inv["mode"] == "full_3beam"
    v_b_true = R_true.T @ v_true_w
    assert float(np.linalg.norm(inv["v_b_hat"] - v_b_true)) < 1e-6
    assert float(np.linalg.norm(inv["v_w_hat"] - v_true_w)) < 1e-6
    assert abs(inv["agl_est_m"] - 320.0) < 1e-4

    # 2. Inject > 4 sigma outlier on beam 1 with prior -> must be rejected cleanly
    v_los_bad = meas["true_v_los_mps"].copy()
    v_los_bad[1] += 2.5  # huge spike >> 4 sigma
    inv_bad = lidar.invert_wls(
        ranges_m=meas["true_ranges_m"],
        v_los_mps=v_los_bad,
        valid_mask=meas["valid_mask"],
        R_hat_wb=R_true,
        omega_hat_b=omega_true_b,
        v_prior_w=v_true_w,
        P_v_prior=np.eye(3) * (0.10**2),
    )
    assert inv_bad["n_rejected"] == 1
    assert bool(inv_bad["gated_mask"][1]) is False
    assert inv_bad["mode"] == "partial_2beam"
    assert float(np.linalg.norm(inv_bad["v_w_hat"] - v_true_w)) < 1e-3

    # 3. Attitude error MUST corrupt world velocity projection (anti-cheat check!)
    R_bad = R_true @ Rotation.from_euler("y", 15.0, degrees=True).as_matrix()
    inv_tilt = lidar.invert_wls(
        ranges_m=meas["true_ranges_m"],
        v_los_mps=meas["true_v_los_mps"],
        valid_mask=meas["valid_mask"],
        R_hat_wb=R_bad,
        omega_hat_b=omega_true_b,
    )
    assert float(np.linalg.norm(inv_tilt["v_w_hat"] - v_true_w)) > 3.0


def test_hda_scanner_rejects_central_hazard_and_picks_safe_bench() -> None:
    """Onboard noisy HDA scanner rejects the 18+ deg nominal pad and selects a safe bench."""
    dem = ShackletonHazardDEM(pad_pos=np.array([0.0, 0.0, 1426.5]))
    prm = LunarLidarHDAParams()
    lidar = DopplerFlashLiDAR(prm)
    scanner = HazardAvoidanceScanner(prm)
    rng = np.random.default_rng(123)

    # Overhead viewpoint at AGL = 500 m
    p_lander = np.array([120.0, 20.0, 1426.5 + 500.0], dtype=np.float64)
    R_lander = np.eye(3, dtype=np.float64)
    pad_est = np.array([0.0, 0.0, 1426.5], dtype=np.float64)

    res = scanner.scan_and_select(p_lander, R_lander, p_lander, R_lander, pad_est, dem, lidar, rng)
    assert res["fallback_used"] is False
    assert res["divert_dist_m"] >= 35.0
    sel_x, sel_y = res["divert_pad_true_w"][:2]
    assert dem.slope_deg(sel_x, sel_y) <= prm.hda_max_slope_deg
    assert dem.roughness(sel_x, sel_y) <= prm.hda_max_roughness_m
    assert dem.is_hazard(sel_x, sel_y) is False

    grid = compute_hda_map_grid(dem)
    assert grid["nominal_slope_deg"] >= 18.0
    assert grid["best_slope_deg"] <= prm.hda_max_slope_deg
    assert grid["best_roughness_m"] <= prm.hda_max_roughness_m


def test_closed_loop_lunar_lidar_hda_vs_baselines() -> None:
    """Deterministic smoke test confirming HDA avoids hazard, no-HDA strikes it, INS drifts."""
    tr = build_lunar_lander_truth(duration_s=240.0, fs_hz=10.0)
    dem = ShackletonHazardDEM(pad_pos=tr["pos_w"][-1])
    n_steps = len(tr["t"])
    rng = np.random.default_rng(2026)

    # Low-noise SelfCal-like gyro stream (~0.01 deg/s std, ~0.08 dph bias)
    gyro_selfcal = rng.normal(0.0, 0.009, size=(n_steps, 3))
    gyro_selfcal += np.array([0.08, -0.06, 0.05]) / 3600.0

    ep_hda = run_lunar_lidar_hda_episode(
        "selfcal_dark_lidar_hda", gyro_selfcal, seed=42, truth=tr, dem=dem, record_history=True
    )
    ep_no_hda = run_lunar_lidar_hda_episode(
        "selfcal_dark_lidar_no_hda", gyro_selfcal, seed=42, truth=tr, dem=dem
    )
    ep_ins = run_lunar_lidar_hda_episode(
        "selfcal_dark_pure_ins", gyro_selfcal, seed=42, truth=tr, dem=dem
    )

    assert ep_hda["hda_triggered"] is True
    assert ep_hda["hazard_strike"] is False
    assert ep_hda["safe_touchdown"] is True
    assert ep_hda["miss_from_divert_m"] < 5.0
    assert ep_hda["touchdown_slope_deg"] <= 8.0
    assert ep_hda["touchdown_roughness_m"] <= 0.35

    # Without HDA, accurate LiDAR guides straight onto the 18+ deg nominal pad hazard
    assert ep_no_hda["hda_triggered"] is False
    assert ep_no_hda["hazard_strike"] is True
    assert ep_no_hda["safe_touchdown"] is False

    # Pure INS drifts substantially worse than LiDAR-aided divert precision
    assert ep_ins["est_pos_err_m"] > ep_hda["miss_from_divert_m"] * 4.0
    assert ep_ins["lidar_lock_steps"] == 0
    assert ep_ins["hazard_strike"] is True
    assert G_MOON == pytest.approx(1.622)
