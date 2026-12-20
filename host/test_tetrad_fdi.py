"""Unit and closed-loop verification tests for Pillar 3: 4-Gyro Tetrad & Parity-Space FDI."""

from __future__ import annotations

import math

import numpy as np
import pytest

from host.gnc_closed_loop import DEG2RAD, build_booster_rtls_aero_truth
from host.tetrad_fdi import (
    TetradFDIEngine,
    TetradGeometry,
    build_tetrad_noise_stream,
    run_tetrad_fdi_campaign,
    run_tetrad_fdi_episode,
)


class TestTetradGeometryInvariants:
    """Exact Potter-Suman / Sturza regular-tetrahedral linear-algebra invariants."""

    def test_unit_rows_and_tight_frame(self) -> None:
        geom = TetradGeometry()
        assert geom.H.shape == (4, 3)
        row_norms = np.linalg.norm(geom.H, axis=1)
        np.testing.assert_allclose(row_norms, np.ones(4), atol=1e-12)

        # Pairwise dot products equal -1/3 for regular tetrahedron
        gram_rows = geom.H @ geom.H.T
        expected_off = -1.0 / 3.0
        for i in range(4):
            for j in range(4):
                if i != j:
                    assert abs(gram_rows[i, j] - expected_off) < 1e-12

        # Exact tight-frame Gram matrix H^T H = (4/3) I_3
        np.testing.assert_allclose(geom.H.T @ geom.H, (4.0 / 3.0) * np.eye(3), atol=1e-12)

        # Singular values all equal sqrt(4/3)
        sv = np.linalg.svd(geom.H, compute_uv=False)
        np.testing.assert_allclose(sv, np.full(3, math.sqrt(4.0 / 3.0)), atol=1e-12)

        # Pseudoinverse and GDOP = 1.5
        np.testing.assert_allclose(geom.H_pinv, 0.75 * geom.H.T, atol=1e-12)
        np.testing.assert_allclose(geom.H_pinv @ geom.H, np.eye(3), atol=1e-12)
        assert abs(geom.gdop_full - 1.5) < 1e-12

    def test_parity_vector_nullspace(self) -> None:
        geom = TetradGeometry()
        assert abs(np.linalg.norm(geom.parity_vec) - 1.0) < 1e-12
        np.testing.assert_allclose(geom.parity_vec @ geom.H, np.zeros(3), atol=1e-12)

        # Matches SVD nullspace up to sign
        v_svd = geom.nullspace_svd()
        assert abs(abs(float(np.dot(v_svd, geom.parity_vec))) - 1.0) < 1e-12

        # Rank(H^T) = 3 => dim null(H^T) = 1
        assert np.linalg.matrix_rank(geom.H.T) == 3

    def test_sub_triad_inverses_and_conditioning(self) -> None:
        geom = TetradGeometry()
        for k in range(4):
            hk = geom.sub_H[k]
            hk_inv = geom.sub_H_pinv[k]
            assert hk.shape == (3, 3)
            np.testing.assert_allclose(hk_inv @ hk, np.eye(3), atol=1e-12)
            sv = np.linalg.svd(hk, compute_uv=False)
            # Exact regular-tetrahedral sub-triad singular values: {2/sqrt(3), 2/sqrt(3), 1/sqrt(3)}
            np.testing.assert_allclose(
                sv,
                np.array([2.0 / math.sqrt(3.0), 2.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]),
                atol=1e-12,
            )
            # Condition number = 2.0; worst-case noise gain = sqrt(3); GDOP = 3/sqrt(2)
            assert abs((sv[0] / sv[-1]) - 2.0) < 1e-12
            assert abs((1.0 / sv[-1]) - math.sqrt(3.0)) < 1e-12
            gdop_k = math.sqrt(float(np.trace(np.linalg.inv(hk.T @ hk))))
            assert abs(gdop_k - math.sqrt(4.5)) < 1e-12

    def test_parity_fundamental_ambiguity(self) -> None:
        geom = TetradGeometry()
        omega = np.array([0.2, -0.1, 0.3], dtype=np.float64)
        y_base = geom.project(omega)
        fault = 40.0 * DEG2RAD
        p_mags = []
        for k in range(4):
            yk = y_base.copy()
            yk[k] += fault
            p_mags.append(abs(geom.parity(yk)))
        # All 4 axes produce identical |parity| => parity alone cannot isolate k
        np.testing.assert_allclose(p_mags, np.full(4, 0.5 * fault), atol=1e-12)


class TestTetradFDIEngine:
    """Streaming detector/isolator unit tests (zero ground-truth peeking)."""

    def test_zero_false_alarms_3000_healthy_steps(self) -> None:
        rng = np.random.default_rng(12345)
        geom = TetradGeometry()
        sigma_dps = 0.010
        fdi = TetradFDIEngine(geometry=geom, sigma_g_dps=sigma_dps)
        dt = 0.01
        g_vec = np.array([0.0, 0.0, 9.80665], dtype=np.float64)
        R = np.eye(3, dtype=np.float64)

        for k in range(3000):
            tk = k * dt
            omega = np.array([0.05 * math.sin(0.7 * tk), 0.04 * math.cos(0.5 * tk), 0.02], dtype=np.float64)
            # Propagate exact body-frame specific force for kinematic consistency
            f_b = R.T @ g_vec + rng.normal(0.0, 0.01, size=3)
            y_4 = geom.project(omega) + rng.normal(0.0, sigma_dps * DEG2RAD, size=4)
            st = fdi.step(y_4, f_b, dt)
            assert not st.fault_detected, f"False alarm at step {k}, parity_z={st.parity_z}"
            assert st.mode == "NOMINAL_4GYRO"
            assert st.isolated_axis is None
            # Advance rotation matrix
            ang = float(np.linalg.norm(omega)) * dt
            if ang > 1e-12:
                axis = omega / float(np.linalg.norm(omega))
                kx, ky, kz = axis
                K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
                R = R @ (np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K))

    @pytest.mark.parametrize("fault_axis", [0, 1, 2, 3])
    @pytest.mark.parametrize("fault_dps", [40.0, -40.0])
    def test_hardover_isolation_all_axes_and_polarities(self, fault_axis: int, fault_dps: float) -> None:
        rng = np.random.default_rng(200 + fault_axis * 11 + (1 if fault_dps > 0 else 2))
        geom = TetradGeometry()
        sigma_dps = 0.010
        fdi = TetradFDIEngine(geometry=geom, sigma_g_dps=sigma_dps)
        dt = 0.01
        g_vec = np.array([0.0, 0.0, 9.80665], dtype=np.float64)
        omega = np.array([0.12, -0.08, 0.05], dtype=np.float64)
        R = np.eye(3, dtype=np.float64)

        for k in range(60):
            f_b = R.T @ g_vec + rng.normal(0.0, 0.01, size=3)
            y_4 = geom.project(omega) + rng.normal(0.0, sigma_dps * DEG2RAD, size=4)
            if k >= 30:
                y_4[fault_axis] = fault_dps * DEG2RAD
            st = fdi.step(y_4, f_b, dt)
            if k < 30:
                assert not st.fault_detected
            elif k == 30:
                assert st.fault_detected
                assert st.detect_steps <= 2
            ang = float(np.linalg.norm(omega)) * dt
            axis = omega / float(np.linalg.norm(omega))
            kx, ky, kz = axis
            K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
            R = R @ (np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K))

        assert st.fault_isolated
        assert st.isolated_axis == fault_axis
        assert st.detect_steps <= 2
        assert st.mode == "RECONFIGURED_3GYRO"
        # Reconstructed body rate matches truth within small sub-triad noise
        err_dps = float(np.linalg.norm(st.omega_hat_rad_s - omega)) * 180.0 / math.pi
        assert err_dps < 0.1

    @pytest.mark.parametrize("fault_axis", [0, 1, 2, 3])
    def test_stuck_zero_isolation_all_axes_during_maneuver(self, fault_axis: int) -> None:
        rng = np.random.default_rng(500 + fault_axis * 17)
        geom = TetradGeometry()
        sigma_dps = 0.010
        fdi = TetradFDIEngine(geometry=geom, sigma_g_dps=sigma_dps)
        dt = 0.01
        g_vec = np.array([0.0, 0.0, 9.80665], dtype=np.float64)
        # Dynamic body rate chosen so every tetrahedral projection |h_k^T omega| > 1.5 dps
        omega = np.array([-26.6, 14.2, -9.8], dtype=np.float64) * DEG2RAD
        R = np.eye(3, dtype=np.float64)

        for k in range(60):
            f_b = R.T @ g_vec + rng.normal(0.0, 0.01, size=3)
            y_4 = geom.project(omega) + rng.normal(0.0, sigma_dps * DEG2RAD, size=4)
            if k >= 30:
                y_4[fault_axis] = 0.0
            st = fdi.step(y_4, f_b, dt)
            if k == 30:
                assert st.fault_detected
                assert st.detect_steps <= 2
            ang = float(np.linalg.norm(omega)) * dt
            axis = omega / float(np.linalg.norm(omega))
            kx, ky, kz = axis
            K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
            R = R @ (np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K))

        assert st.fault_isolated
        assert st.isolated_axis == fault_axis
        assert st.detect_steps <= 2
        err_dps = float(np.linalg.norm(st.omega_hat_rad_s - omega)) * 180.0 / math.pi
        assert err_dps < 0.1

    def test_clear_fault_latch_recovery(self) -> None:
        geom = TetradGeometry()
        fdi = TetradFDIEngine(geometry=geom, sigma_g_dps=0.010)
        f_b = np.array([0.0, 0.0, 9.80665], dtype=np.float64)
        y_ok = geom.project(np.array([0.05, 0.0, 0.0]))
        for _ in range(5):
            fdi.step(y_ok, f_b, 0.01)
        y_bad = y_ok.copy()
        y_bad[2] = 40.0 * DEG2RAD
        for _ in range(3):
            st = fdi.step(y_bad, f_b, 0.01)
        assert st.fault_isolated and st.isolated_axis == 2

        fdi.clear_fault_latch()
        st2 = fdi.step(y_ok, f_b, 0.01)
        assert not st2.fault_detected
        assert st2.isolated_axis is None
        assert st2.mode == "NOMINAL_4GYRO"
        assert abs(st2.gdop_active - 1.5) < 1e-12


class TestBoosterRTLSClosedLoop:
    """Closed-loop Booster RTLS mid-burn fault tolerance verification."""

    def test_hardover_and_stuck_zero_smoke(self) -> None:
        truth = build_booster_rtls_aero_truth(duration_s=300.0, fs_hz=10.0)
        rng = np.random.default_rng(777)
        noise_3 = rng.normal(0.0, 0.008, size=(len(truth["t"]), 3))
        noise_4 = build_tetrad_noise_stream(noise_3)

        # 1) 4-Gyro Tetrad + FDI survives +40 dps hardover at t = 12 s
        ep_ho = run_tetrad_fdi_episode(
            truth=truth,
            gyro_noise_dps=noise_4,
            tier_key="stage1_v4_selfcal",
            vre_dph_g2=0.15,
            sigma_g_dps=0.010,
            use_tetrad=True,
            use_fdi=True,
            fault_type="hardover",
            fault_axis=1,
            fault_dps=40.0,
            fault_time_s=12.0,
            seed=101,
        )
        assert ep_ho["isolation_correct"]
        assert ep_ho["detect_steps"] is not None and ep_ho["detect_steps"] <= 2
        assert ep_ho["false_alarms"] == 0
        assert ep_ho["safe"], f"Expected safe touchdown, got {ep_ho}"
        assert ep_ho["miss_m"] < 5.0

        # 2) 4-Gyro Tetrad + FDI survives 0 dps stuck-zero at t = 102 s (dynamic entry burn flip)
        ep_sz = run_tetrad_fdi_episode(
            truth=truth,
            gyro_noise_dps=noise_4,
            tier_key="stage1_v4_selfcal",
            vre_dph_g2=0.15,
            sigma_g_dps=0.010,
            use_tetrad=True,
            use_fdi=True,
            fault_type="stuck_zero",
            fault_axis=2,
            fault_dps=0.0,
            fault_time_s=102.0,
            seed=202,
        )
        assert ep_sz["isolation_correct"]
        assert ep_sz["detect_steps"] is not None and ep_sz["detect_steps"] <= 2
        assert ep_sz["false_alarms"] == 0
        assert ep_sz["safe"], f"Expected safe touchdown, got {ep_sz}"
        assert ep_sz["miss_m"] < 5.0

        # 3) 3-Axis Triad without FDI crashes under +40 dps hardover
        ep_tr = run_tetrad_fdi_episode(
            truth=truth,
            gyro_noise_dps=noise_3,
            tier_key="stage1_v4_selfcal",
            vre_dph_g2=0.15,
            sigma_g_dps=0.010,
            use_tetrad=False,
            use_fdi=False,
            fault_type="hardover",
            fault_axis=1,
            fault_dps=40.0,
            fault_time_s=12.0,
            seed=303,
        )
        assert not ep_tr["safe"]
        assert ep_tr["miss_m"] > 25.0

    def test_campaign_api_smoke(self) -> None:
        from pathlib import Path

        npz_path = Path("/tmp/stage1_v5_booster_silicon_20shot.npz")
        if not npz_path.exists():
            pytest.skip("Silicon NPZ not present in this environment")
        res = run_tetrad_fdi_campaign(silicon_npz=npz_path, n_runs=4, capture_sample=True)
        for key in ("tetrad_fdi_hardover", "tetrad_fdi_stuck_zero"):
            reg = res["regimes"][key]
            assert reg["isolation_pct"] == 100.0
            assert reg["success_count"] == 4
            assert reg["max_detect_steps"] <= 2
            assert reg["false_alarms_total"] == 0
        assert res["regimes"]["triad_no_fdi_hardover"]["success_count"] == 0
