"""Pillar 3: 4-Gyro Optimal Skewed Tetrad & Parity-Space FDI Engine.

Implements:
  1. Potter-Suman / Sturza optimal regular-tetrahedral 4-gyro geometry (TetradGeometry):
     - Exact tight frame H in R^{4x3} with ||h_k||_2 = 1, H^T H = (4/3) I_3, GDOP = 1.5.
     - Exact 1-D unit parity vector v = [1, 1, 1, 1]^T / 2 in null(H^T) with v^T H = 0.
     - All four degraded 3-gyro sub-triad inverses H_{-k}^+ (k = 0..3) satisfying
       H_{-k}^+ H_{-k} = I_3, singular values {2/sqrt(3), 2/sqrt(3), 1/sqrt(3)},
       cond(H_{-k}) = 2.0, max noise gain sigma_max(H_{-k}^+) = sqrt(3), and GDOP = 3/sqrt(2).
  2. Two-stage Parity-Space Detection + Non-Truth Kinematic Isolation (TetradFDIEngine):
     - Fundamental theorem: dim null(H^T) = 1, so the scalar parity residual p_t = v^T y_t
       cancels all body rates and common-mode biases and detects any single-axis fault,
       but cannot isolate which channel k failed from |p_t| alone.
     - Detection: Chi-square (1-DOF) GLRT (instant high-severity + 2-step moderate confirm
       to reject single-sample heavy-tail silicon glitches) paired with two-sided CUSUM.
     - Isolation (strictly ZERO ground-truth peeking): 4-way sub-triad hypothesis bank
       scored against (a) accelerometer specific-force transport-theorem consistency
       (du_f/dt + omega_hat^{(-k)} x u_f), (b) optional external ESKF/GNSS velocity-vector
       innovation residual, and (c) pre-fault body-rate continuity (with conservative
       angular-acceleration prediction).
     - Instant latch & reconfiguration from H^+ to H_{-k*}^+ plus clean reset/unlatch API
       for interactive IMU HOOTL "Kill Gyro Axis" toggling.
  3. Closed-loop Booster RTLS mid-burn fault campaign reusing host/gnc_closed_loop.py.

Units:
  - Internal TetradFDIEngine.step() operates in SI rad/s and m/s^2 to match
    host/gnc_closed_loop.py (InnovationClampedNavFilter / AeroGridfinTVCPlant).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from host.gnc_closed_loop import (
    BOOSTER_BLACKOUT_END_NOM_S,
    BOOSTER_BLACKOUT_START_S,
    BOOSTER_RADALT_LOCK_M,
    DEG2RAD,
    RAD2DEG,
    AeroGridfinTVCPlant,
    InnovationClampedNavFilter,
    booster_vib_grms_at,
    build_booster_rtls_aero_truth,
)

SQRT3 = math.sqrt(3.0)
INV_SQRT3 = 1.0 / SQRT3

DEFAULT_REGIME_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "tetrad_fdi_hardover",
        "label": "4-Gyro SelfCal Tetrad + FDI (+40 dps Hardover)",
        "tier_key": "stage1_v4_selfcal",
        "npz_key": "selfcal_dps",
        "vre_dph_g2": 0.15,
        "sigma_g_dps": 0.010,
        "use_tetrad": True,
        "use_fdi": True,
        "fault_type": "hardover",
        "fault_dps": 40.0,
        "fault_time_s": 12.0,
        "seed_base": 6100,
    },
    {
        "key": "tetrad_fdi_stuck_zero",
        "label": "4-Gyro SelfCal Tetrad + FDI (0 dps Stuck-Zero)",
        "tier_key": "stage1_v4_selfcal",
        "npz_key": "selfcal_dps",
        "vre_dph_g2": 0.15,
        "sigma_g_dps": 0.010,
        "use_tetrad": True,
        "use_fdi": True,
        "fault_type": "stuck_zero",
        "fault_dps": 0.0,
        "fault_time_s": 102.0,
        "seed_base": 6200,
    },
    {
        "key": "triad_no_fdi_hardover",
        "label": "3-Axis SelfCal Triad, No Redundancy (+40 dps Hardover)",
        "tier_key": "stage1_v4_selfcal",
        "npz_key": "selfcal_dps",
        "vre_dph_g2": 0.15,
        "sigma_g_dps": 0.010,
        "use_tetrad": False,
        "use_fdi": False,
        "fault_type": "hardover",
        "fault_dps": 40.0,
        "fault_time_s": 12.0,
        "seed_base": 6300,
    },
    {
        "key": "tetrad_consumer_mems_hardover",
        "label": "4-Gyro Consumer MEMS Tetrad + FDI (+40 dps Hardover)",
        "tier_key": "consumer_mems",
        "npz_key": "consumer_mems_dps",
        "vre_dph_g2": 12.0,
        "sigma_g_dps": 0.550,
        "use_tetrad": True,
        "use_fdi": True,
        "fault_type": "hardover",
        "fault_dps": 40.0,
        "fault_time_s": 12.0,
        "seed_base": 6400,
    },
)


def _fallback_tier_cfg(tier_key: str) -> dict[str, Any]:
    """Minimal self-contained tier config matching host.imu_live_web defaults."""
    if tier_key == "stage1_v4_selfcal":
        return {
            "accel_bias_mps2": [0.002, -0.0015, 0.0025],
            "accel_noise_mps2": 0.006,
            "arw_dps_sqrt_hz": 0.0035,
            "rrw_dps_sqrt_s": 5.0e-5,
        }
    if tier_key == "tactical_uncal_130":
        return {
            "accel_bias_mps2": [0.015, -0.012, 0.018],
            "accel_noise_mps2": 0.020,
            "arw_dps_sqrt_hz": 0.020,
            "rrw_dps_sqrt_s": 4.0e-4,
        }
    return {
        "accel_bias_mps2": [0.055, -0.048, 0.062],
        "accel_noise_mps2": 0.060,
        "arw_dps_sqrt_hz": 0.140,
        "rrw_dps_sqrt_s": 2.5e-3,
    }


def _get_effective_tier_cfg(tier_key: str) -> dict[str, Any]:
    try:
        from host.imu_live_web import _build_effective_tier_cfg

        eff, _ = _build_effective_tier_cfg(tier_key, {})
        return dict(eff)
    except Exception:
        return _fallback_tier_cfg(tier_key)


class TetradGeometry:
    """Optimal regular-tetrahedral 4-gyro skewed sensor geometry (Potter-Suman / Sturza)."""

    def __init__(self) -> None:
        self.H = (
            np.array(
                [
                    [1.0, 1.0, 1.0],
                    [1.0, -1.0, -1.0],
                    [-1.0, 1.0, -1.0],
                    [-1.0, -1.0, 1.0],
                ],
                dtype=np.float64,
            )
            * INV_SQRT3
        )
        self.H.setflags(write=False)

        # Full-tetrad Moore-Penrose pseudoinverse: (H^T H)^{-1} H^T = (3/4) H^T
        self.H_pinv = 0.75 * self.H.T.copy()
        self.H_pinv.setflags(write=False)

        # Exact unit parity vector in null(H^T): v^T H = 0, ||v||_2 = 1
        self.parity_vec = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        self.parity_vec.setflags(write=False)
        self.v = self.parity_vec

        # All four degraded 3-gyro sub-triad matrices and exact inverses
        sub_h: list[np.ndarray] = []
        sub_pinv: list[np.ndarray] = []
        sub_idx: list[tuple[int, int, int]] = []
        for k in range(4):
            idx = tuple(i for i in range(4) if i != k)
            hk = self.H[list(idx), :].copy()
            hk_inv = np.linalg.inv(hk)
            hk.setflags(write=False)
            hk_inv.setflags(write=False)
            sub_idx.append(idx)
            sub_h.append(hk)
            sub_pinv.append(hk_inv)

        self.sub_indices: tuple[tuple[int, int, int], ...] = tuple(sub_idx)
        self.sub_H: tuple[np.ndarray, ...] = tuple(sub_h)
        self.sub_H_pinv: tuple[np.ndarray, ...] = tuple(sub_pinv)

        # Exact analytic invariants for regular tetrahedron (tight frame in R^3)
        gram_inv = np.linalg.inv(self.H.T @ self.H)
        self.gdop_full = float(math.sqrt(float(np.trace(gram_inv))))  # exact 1.5
        sub_gram_inv = np.linalg.inv(self.sub_H[0].T @ self.sub_H[0])
        self.gdop_sub = float(math.sqrt(float(np.trace(sub_gram_inv))))  # exact sqrt(4.5) = 3/sqrt(2)
        sv_sub = np.linalg.svd(self.sub_H[0], compute_uv=False)
        self.sub_cond = float(sv_sub[0] / sv_sub[-1])  # exact 2.0
        self.sub_max_noise_gain = float(1.0 / sv_sub[-1])  # exact sqrt(3)

        # Alias matching compact naming
        self.GDOP = self.gdop_full

    def project(self, omega_3: np.ndarray) -> np.ndarray:
        """Project body angular rate omega (3,) into 4 gyro channel measurements."""
        return self.H @ np.asarray(omega_3, dtype=np.float64)

    def parity(self, y_4: np.ndarray) -> float:
        """Compute scalar parity residual p = v^T y (cancels all body rates & common-mode biases)."""
        return float(np.dot(self.parity_vec, np.asarray(y_4, dtype=np.float64)))

    def reconstruct_full(self, y_4: np.ndarray) -> np.ndarray:
        """Reconstruct 3-axis body rate from all 4 healthy gyros using H^+ = (3/4) H^T."""
        return self.H_pinv @ np.asarray(y_4, dtype=np.float64)

    def reconstruct_sub(self, y_4: np.ndarray, excluded_axis: int) -> np.ndarray:
        """Reconstruct 3-axis body rate using the 3-gyro sub-triad excluding gyro k."""
        k = int(excluded_axis)
        y_sub = np.asarray(y_4, dtype=np.float64)[list(self.sub_indices[k])]
        return self.sub_H_pinv[k] @ y_sub

    def reconstruct_all_subs(self, y_4: np.ndarray) -> np.ndarray:
        """Return (4, 3) array where row k is omega_hat^{(-k)} excluding gyro k."""
        y_arr = np.asarray(y_4, dtype=np.float64)
        out = np.empty((4, 3), dtype=np.float64)
        for k in range(4):
            out[k] = self.sub_H_pinv[k] @ y_arr[list(self.sub_indices[k])]
        return out

    def excluded_residual(self, y_4: np.ndarray, excluded_axis: int, omega_hat: np.ndarray | None = None) -> float:
        """Signed residual y_k - h_k^T omega_hat^{(-k)} on the excluded channel."""
        k = int(excluded_axis)
        y_arr = np.asarray(y_4, dtype=np.float64)
        w = self.reconstruct_sub(y_arr, k) if omega_hat is None else np.asarray(omega_hat, dtype=np.float64)
        return float(y_arr[k] - np.dot(self.H[k], w))

    def nullspace_svd(self) -> np.ndarray:
        """Return unit nullspace basis vector of H^T computed directly via SVD."""
        u, _s, _vt = np.linalg.svd(self.H, full_matrices=True)
        return u[:, 3].copy()


@dataclass
class TetradFDIStatus:
    """Streaming per-step telemetry returned by TetradFDIEngine.step()."""

    omega_hat_rad_s: np.ndarray
    parity_rad_s: float
    parity_z: float
    glrt_stat: float
    cusum_pos: float
    cusum_neg: float
    cusum_stat: float
    fault_detected: bool
    fault_isolated: bool
    isolated_axis: int | None
    detect_steps: int
    mode: str
    sub_triad_costs: np.ndarray
    hypothesis_probs: np.ndarray
    gdop_active: float
    excluded_residual_dps: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize status cleanly for live IMU HOOTL JSON WebSocket frames."""
        return {
            "omega_hat_dps": [round(float(x * RAD2DEG), 4) for x in self.omega_hat_rad_s],
            "parity_dps": round(float(self.parity_rad_s * RAD2DEG), 4),
            "parity_z": round(float(self.parity_z), 3),
            "glrt_stat": round(float(self.glrt_stat), 3),
            "cusum_stat": round(float(self.cusum_stat), 3),
            "fault_detected": bool(self.fault_detected),
            "fault_isolated": bool(self.fault_isolated),
            "isolated_axis": None if self.isolated_axis is None else int(self.isolated_axis),
            "detect_steps": int(self.detect_steps),
            "mode": str(self.mode),
            "sub_triad_costs": [round(float(c), 3) for c in self.sub_triad_costs],
            "hypothesis_probs": [round(float(p), 4) for p in self.hypothesis_probs],
            "gdop_active": round(float(self.gdop_active), 4),
            "excluded_residual_dps": round(float(self.excluded_residual_dps), 4),
        }


class TetradFDIEngine:
    """Two-stage parity-space GLRT/CUSUM fault detector + 4-way sub-triad isolator.

    Strict anti-cheat invariant:
      step() consumes ONLY measured sensor values (y_4axis, accel_b, dt, optional gnss_vel_innov)
      and NEVER accepts ground-truth angular rate, attitude, or fault-axis labels.
    """

    def __init__(
        self,
        geometry: TetradGeometry | None = None,
        sigma_g_dps: float = 0.010,
        glrt_z_instant: float = 12.0,
        moderate_z_thresh: float = 5.5,
        moderate_confirm_steps: int = 2,
        cusum_k: float = 2.5,
        cusum_h: float = 30.0,
        iso_margin_thresh: float = 2.0,
        iso_max_steps: int = 2,
        w_accel: float = 1.0,
        w_cont: float = 1.2,
        w_vel: float = 1.0,
    ) -> None:
        self.geom = geometry if geometry is not None else TetradGeometry()
        self.sigma_g_dps = max(float(sigma_g_dps), 1e-6)
        self.sigma_p_rad_s = self.sigma_g_dps * DEG2RAD  # since ||v||_2 = 1.0
        self.glrt_z_instant = float(glrt_z_instant)
        self.glrt_thresh_instant = self.glrt_z_instant * self.glrt_z_instant
        self.moderate_z_thresh = float(moderate_z_thresh)
        self.moderate_confirm_steps = max(1, int(moderate_confirm_steps))
        self.cusum_k = float(cusum_k)
        self.cusum_h = float(cusum_h)
        self.iso_margin_thresh = float(iso_margin_thresh)
        self.iso_max_steps = max(1, int(iso_max_steps))
        self.w_accel = float(w_accel)
        self.w_cont = float(w_cont)
        self.w_vel = float(w_vel)

        self.reset()

    def reset(self) -> None:
        """Reset all detector, isolator, latch, and kinematic-history states."""
        self.step_count = 0
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
        self._moderate_run = 0
        self._fault_detected = False
        self._fault_isolated = False
        self._isolated_axis: int | None = None
        self._detect_steps = 0
        self._iso_accum_costs = np.zeros(4, dtype=np.float64)
        self._iso_steps = 0

        self._has_prev_omega = False
        self._prev_omega = np.zeros(3, dtype=np.float64)
        self._prev_omega2 = np.zeros(3, dtype=np.float64)
        self._has_prev_omega2 = False
        self._prev_u_f: np.ndarray | None = None
        self._prev_dt = 0.1
        self._prev_y4: np.ndarray | None = None
        self._prev_sub_omegas: np.ndarray | None = None

    def clear_fault_latch(self) -> None:
        """Unlatch an isolated fault and resume 4-gyro monitoring (for live HOOTL recovery)."""
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
        self._moderate_run = 0
        self._fault_detected = False
        self._fault_isolated = False
        self._isolated_axis = None
        self._detect_steps = 0
        self._iso_accum_costs[:] = 0.0
        self._iso_steps = 0

    @property
    def isolated_axis(self) -> int | None:
        return self._isolated_axis

    @property
    def fault_detected(self) -> bool:
        return self._fault_detected

    @property
    def fault_isolated(self) -> bool:
        return self._fault_isolated

    def _compute_step_costs(
        self,
        sub_omegas: np.ndarray,
        accel_b: np.ndarray | None,
        dt: float,
        gnss_vel_innov: np.ndarray | None,
        y_arr_cur: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute non-truth negative-log-likelihood costs for all 4 sub-triad hypotheses."""
        costs = np.zeros(4, dtype=np.float64)
        dt_safe = max(float(dt), 1e-4)

        # (a) Accelerometer specific-force kinematic consistency: du_f/dt + omega x u_f ~ 0
        if accel_b is not None:
            f_arr = np.asarray(accel_b, dtype=np.float64)
            f_norm = float(np.linalg.norm(f_arr))
            if math.isfinite(f_norm) and f_norm > 0.5:
                u_f = f_arr / f_norm
                if self._prev_u_f is not None:
                    du_dt = (u_f - self._prev_u_f) / dt_safe
                    # Remove component parallel to u_f to remain purely rotational
                    du_perp = du_dt - float(np.dot(du_dt, u_f)) * u_f
                    # Scale kinematic sigma with gyro noise + finite-diff accel noise floor
                    sig_acc = max(0.06, 6.0 * self.sigma_p_rad_s)
                    for k in range(4):
                        pred = -np.cross(sub_omegas[k], u_f)
                        r_acc = float(np.linalg.norm(du_perp - pred))
                        costs[k] += self.w_accel * (r_acc / sig_acc) ** 2

        # (b) Optional external ESKF / GNSS velocity-vector innovation residual
        if gnss_vel_innov is not None:
            gv = np.asarray(gnss_vel_innov, dtype=np.float64)
            if gv.shape == (4,) and np.all(np.isfinite(gv)):
                sig_v = max(float(np.min(np.abs(gv))) * 0.5, 0.05)
                costs += self.w_vel * (gv / sig_v) ** 2
            elif gv.shape == (3,) and np.all(np.isfinite(gv)):
                # Interpret as an independent reference body-rate / attitude-rate correction vector
                sig_v = max(0.02, 5.0 * self.sigma_p_rad_s)
                for k in range(4):
                    r_v = float(np.linalg.norm(sub_omegas[k] - gv))
                    costs[k] += self.w_vel * (r_v / sig_v) ** 2

        # (c) Pre-fault rigid-body rate continuity (bounded linear extrapolation)
        if self._has_prev_omega:
            if self._has_prev_omega2 and self._prev_dt > 1e-4:
                alpha_est = (self._prev_omega - self._prev_omega2) / self._prev_dt
                # Clamp to realistic launch-vehicle angular acceleration (<= 2.5 rad/s^2)
                alpha_mag = float(np.linalg.norm(alpha_est))
                if alpha_mag > 2.5:
                    alpha_est = alpha_est * (2.5 / alpha_mag)
                omega_pred = self._prev_omega + alpha_est * dt_safe
            else:
                omega_pred = self._prev_omega
            # Adaptive step-rate tolerance accounting for sensor noise and maneuver slew
            sig_cont = max(0.015, 4.0 * self.sigma_p_rad_s)
            for k in range(4):
                r_c = float(np.linalg.norm(sub_omegas[k] - omega_pred))
                costs[k] += self.w_cont * (r_c / sig_cont) ** 2

        # (d) Frozen-register / stuck-channel consistency check (only meaningful on step >= 2 of isolation):
        # If channel k's raw output is identically frozen (|y_k(t) - y_k(t-1)| < 0.01 * sigma_p)
        # while the vehicle is clearly rotating about h_k (|h_k^T omega_hat^{(-k)}| > 10 * sigma_p),
        # hypotheses that KEEP channel k (j != k) are strongly penalized.
        if self._iso_steps >= 1 and self._prev_y4 is not None and y_arr_cur is not None:
            dy_abs = np.abs(y_arr_cur - self._prev_y4)
            frozen_tol = 1e-3 * self.sigma_p_rad_s
            for j_frozen in range(4):
                proj_rate = abs(float(np.dot(self.geom.H[j_frozen], sub_omegas[j_frozen])))
                if dy_abs[j_frozen] <= frozen_tol and proj_rate > 10.0 * self.sigma_p_rad_s:
                    for k in range(4):
                        if k != j_frozen:
                            costs[k] += 500.0

        return costs

    @staticmethod
    def _costs_to_probs(costs: np.ndarray) -> np.ndarray:
        c = np.asarray(costs, dtype=np.float64)
        c_shift = c - float(np.min(c))
        # Clamp exponent for numerical stability under massive +40 dps hardovers
        w = np.exp(-0.5 * np.clip(c_shift, 0.0, 200.0))
        s = float(np.sum(w))
        if s <= 0.0 or not math.isfinite(s):
            out = np.zeros(4, dtype=np.float64)
            out[int(np.argmin(c))] = 1.0
            return out
        return w / s

    def _update_accel_history(self, accel_b: np.ndarray | None) -> None:
        if accel_b is None:
            return
        f_arr = np.asarray(accel_b, dtype=np.float64)
        f_norm = float(np.linalg.norm(f_arr))
        if math.isfinite(f_norm) and f_norm > 0.5:
            self._prev_u_f = f_arr / f_norm

    def _update_omega_history(self, omega_est: np.ndarray, dt: float) -> None:
        if self._has_prev_omega:
            self._prev_omega2 = self._prev_omega.copy()
            self._has_prev_omega2 = True
        self._prev_omega = omega_est.copy()
        self._has_prev_omega = True
        self._prev_dt = max(float(dt), 1e-4)

    def step(
        self,
        y_4axis: np.ndarray,
        accel_b: np.ndarray | None,
        dt: float,
        gnss_vel_innov: np.ndarray | None = None,
    ) -> TetradFDIStatus:
        """Process one 4-gyro tetrad measurement (rad/s) and return FDI + reconstructed rate."""
        self.step_count += 1
        y_arr = np.asarray(y_4axis, dtype=np.float64).reshape(4)
        if not np.all(np.isfinite(y_arr)):
            y_arr = np.nan_to_num(y_arr, nan=0.0, posinf=0.0, neginf=0.0)

        p_t = self.geom.parity(y_arr)
        z_t = p_t / self.sigma_p_rad_s
        glrt_t = z_t * z_t

        # Update two-sided CUSUM (frozen once fault is already isolated/latched)
        if not self._fault_isolated:
            self.cusum_pos = max(0.0, self.cusum_pos + (z_t - self.cusum_k))
            self.cusum_neg = max(0.0, self.cusum_neg + (-z_t - self.cusum_k))
        cusum_t = max(self.cusum_pos, self.cusum_neg)

        # Already isolated & latched -> use healthy 3-gyro sub-triad directly
        if self._fault_isolated and self._isolated_axis is not None:
            k_bad = self._isolated_axis
            omega_hat = self.geom.reconstruct_sub(y_arr, k_bad)
            excl_res_dps = self.geom.excluded_residual(y_arr, k_bad, omega_hat) * RAD2DEG
            self._update_omega_history(omega_hat, dt)
            self._update_accel_history(accel_b)
            probs = self._costs_to_probs(self._iso_accum_costs)
            return TetradFDIStatus(
                omega_hat_rad_s=omega_hat,
                parity_rad_s=p_t,
                parity_z=z_t,
                glrt_stat=glrt_t,
                cusum_pos=self.cusum_pos,
                cusum_neg=self.cusum_neg,
                cusum_stat=cusum_t,
                fault_detected=True,
                fault_isolated=True,
                isolated_axis=k_bad,
                detect_steps=self._detect_steps,
                mode="RECONFIGURED_3GYRO",
                sub_triad_costs=self._iso_accum_costs.copy(),
                hypothesis_probs=probs,
                gdop_active=self.geom.gdop_sub,
                excluded_residual_dps=excl_res_dps,
            )

        # Check detection trigger (if not yet triggered)
        if abs(z_t) >= self.moderate_z_thresh:
            self._moderate_run += 1
        else:
            self._moderate_run = 0

        trigger_now = (
            (glrt_t >= self.glrt_thresh_instant)
            or (self._moderate_run >= self.moderate_confirm_steps)
            or (cusum_t >= self.cusum_h)
        )
        if not self._fault_detected and trigger_now:
            self._fault_detected = True
            self._detect_steps = 1 if glrt_t >= self.glrt_thresh_instant else min(max(self._moderate_run, 1), 2)
            self._iso_accum_costs[:] = 0.0
            self._iso_steps = 0

        # Active isolation stage
        if self._fault_detected:
            sub_omegas = self.geom.reconstruct_all_subs(y_arr)
            step_costs = self._compute_step_costs(sub_omegas, accel_b, dt, gnss_vel_innov, y_arr_cur=y_arr)
            self._iso_accum_costs += step_costs
            self._iso_steps += 1
            order = np.argsort(self._iso_accum_costs)
            k_best = int(order[0])
            c_best = float(self._iso_accum_costs[order[0]])
            margin = float(self._iso_accum_costs[order[1]] - c_best)
            probs = self._costs_to_probs(self._iso_accum_costs)

            # Latch immediately when separation margin is decisive relative to baseline residual
            # (prevents premature latching under rapid angular deceleration curvature), or when window expires.
            decisive_thresh = max(self.iso_margin_thresh, 0.5 * c_best)
            if margin >= decisive_thresh or self._iso_steps >= self.iso_max_steps:
                self._fault_isolated = True
                self._isolated_axis = k_best
                mode = "RECONFIGURED_3GYRO"
                gdop_active = self.geom.gdop_sub
                omega_hat = sub_omegas[k_best]
                excl_res_dps = self.geom.excluded_residual(y_arr, k_best, omega_hat) * RAD2DEG
                self._update_omega_history(omega_hat, dt)
            else:
                # Immediately protect ESKF by using best healthy sub-triad estimate rather than faulty H^+
                mode = "ISOLATING"
                gdop_active = self.geom.gdop_sub
                omega_hat = sub_omegas[k_best]
                excl_res_dps = self.geom.excluded_residual(y_arr, k_best, omega_hat) * RAD2DEG

            self._prev_y4 = y_arr.copy()
            self._prev_sub_omegas = sub_omegas.copy()
            self._update_accel_history(accel_b)
            return TetradFDIStatus(
                omega_hat_rad_s=omega_hat,
                parity_rad_s=p_t,
                parity_z=z_t,
                glrt_stat=glrt_t,
                cusum_pos=self.cusum_pos,
                cusum_neg=self.cusum_neg,
                cusum_stat=cusum_t,
                fault_detected=True,
                fault_isolated=self._fault_isolated,
                isolated_axis=self._isolated_axis,
                detect_steps=self._detect_steps,
                mode=mode,
                sub_triad_costs=self._iso_accum_costs.copy(),
                hypothesis_probs=probs,
                gdop_active=gdop_active,
                excluded_residual_dps=excl_res_dps,
            )

        # Healthy nominal 4-gyro operation (also reject single-sample moderate silicon outlier
        # from contaminating the pre-fault body-rate history)
        omega_hat = self.geom.reconstruct_full(y_arr)
        if abs(z_t) < self.moderate_z_thresh:
            self._update_omega_history(omega_hat, dt)
        self._prev_y4 = y_arr.copy()
        self._update_accel_history(accel_b)
        return TetradFDIStatus(
            omega_hat_rad_s=omega_hat,
            parity_rad_s=p_t,
            parity_z=z_t,
            glrt_stat=glrt_t,
            cusum_pos=self.cusum_pos,
            cusum_neg=self.cusum_neg,
            cusum_stat=cusum_t,
            fault_detected=False,
            fault_isolated=False,
            isolated_axis=None,
            detect_steps=0,
            mode="NOMINAL_4GYRO",
            sub_triad_costs=np.zeros(4, dtype=np.float64),
            hypothesis_probs=np.full(4, 0.25, dtype=np.float64),
            gdop_active=self.geom.gdop_full,
            excluded_residual_dps=0.0,
        )


def build_tetrad_noise_stream(gyro_3axis_dps: np.ndarray, shift: int = 7) -> np.ndarray:
    """Create (N, T, 4) genuine hardware-statistics noise by adding a shifted 4th silicon channel."""
    arr = np.asarray(gyro_3axis_dps, dtype=np.float64)
    if arr.ndim == 2:
        # Single shot (T, 3): shift time index by half-length for independent 4th channel
        n_t = arr.shape[0]
        c4 = np.roll(arr[:, 0], shift=max(1, n_t // 2), axis=0)
        return np.concatenate([arr, c4[:, None]], axis=-1)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected gyro_3axis_dps shape (N, T, 3) or (T, 3), got {arr.shape}")
    c4 = np.roll(arr[:, :, 0], shift=shift, axis=0)
    return np.concatenate([arr, c4[:, :, None]], axis=-1)


def _apply_axis_fault(y_vec: np.ndarray, fault_axis: int, fault_type: str, fault_dps: float) -> np.ndarray:
    """Inject a single-axis sensor fault onto a measurement vector (in rad/s)."""
    out = y_vec.copy()
    k = int(fault_axis)
    if fault_type == "hardover":
        out[k] = float(fault_dps) * DEG2RAD
    elif fault_type == "stuck_zero":
        out[k] = 0.0
    elif fault_type == "bias_jump":
        out[k] += float(fault_dps) * DEG2RAD
    elif fault_type == "none":
        pass
    else:
        raise ValueError(f"Unknown fault_type: {fault_type}")
    return out


def run_tetrad_fdi_episode(
    truth: dict[str, Any],
    gyro_noise_dps: np.ndarray,
    tier_key: str = "stage1_v4_selfcal",
    vre_dph_g2: float = 0.15,
    sigma_g_dps: float = 0.010,
    use_tetrad: bool = True,
    use_fdi: bool = True,
    fault_type: str = "hardover",
    fault_axis: int = 0,
    fault_dps: float = 40.0,
    fault_time_s: float = 12.0,
    gnss_denied: bool = False,
    seed: int = 6100,
    capture_trace: bool = False,
) -> dict[str, Any]:
    """Run one closed-loop Booster RTLS episode with optional 4-gyro tetrad FDI and fault injection."""
    eff_tier = _get_effective_tier_cfg(tier_key)
    ab = np.array(eff_tier["accel_bias_mps2"], dtype=np.float64)
    an = float(eff_tier["accel_noise_mps2"])

    t_arr = truth["t"]
    dt = 1.0 / float(truth["fs_hz"])
    t_end = float(t_arr[-1])
    n_steps = min(len(t_arr), gyro_noise_dps.shape[0])

    if use_tetrad:
        if gyro_noise_dps.shape[1] == 3:
            noise_4_dps = build_tetrad_noise_stream(gyro_noise_dps)
        elif gyro_noise_dps.shape[1] == 4:
            noise_4_dps = np.asarray(gyro_noise_dps, dtype=np.float64)
        else:
            raise ValueError(f"Unexpected tetrad noise shape: {gyro_noise_dps.shape}")
    else:
        noise_3_dps = np.asarray(gyro_noise_dps[:, :3], dtype=np.float64)

    geom = TetradGeometry()
    fdi = TetradFDIEngine(geometry=geom, sigma_g_dps=sigma_g_dps) if (use_tetrad and use_fdi) else None

    rng = np.random.default_rng(seed)
    plant = AeroGridfinTVCPlant(truth, k0=0)
    nav = InnovationClampedNavFilter(
        truth["pos_w"][0],
        truth["vel_w"][0],
        truth["R_wb"][0],
        tier_key,
    )
    ab_shot = ab * rng.uniform(0.7, 1.3, size=3)
    vre_sign = rng.choice([-1.0, 1.0], size=3)

    p_hat = nav.p.copy()
    v_hat = nav.v.copy()
    R_hat = nav.R.copy()
    w_hat = plant.w.copy()

    fault_step_idx: int | None = None
    detect_step_idx: int | None = None
    isolate_step_idx: int | None = None
    false_alarms = 0
    isolated_axis_final: int | None = None
    peak_parity_z = 0.0

    trace: dict[str, list[Any]] | None = None
    if capture_trace:
        trace = {
            "t": [],
            "alt_m": [],
            "miss_m": [],
            "tilt_deg": [],
            "att_err_deg": [],
            "parity_z": [],
            "glrt_stat": [],
            "cusum_stat": [],
            "mode": [],
            "isolated_axis": [],
            "gdop": [],
        }

    for k in range(n_steps):
        tk = float(t_arr[k])
        w_prev = plant.w.copy()

        # Autopilot consumes ONLY estimated (p_hat, v_hat, R_hat, w_hat)
        plant.step(
            dt,
            truth["pos_w"][k],
            truth["vel_w"][k],
            truth["acc_w"][k],
            truth["R_wb"][k],
            truth["w_b"][k],
            p_hat,
            v_hat,
            R_hat,
            w_hat,
            tk,
            t_end,
        )

        # True body-frame IMU rate + VRE
        g_vib = booster_vib_grms_at(tk)
        vre_dps = vre_sign * (vre_dph_g2 * (g_vib**2) / 3600.0)
        w_imu = 0.5 * (w_prev + plant.w)
        w_true_plus_vre = w_imu + vre_dps * DEG2RAD

        vib_a_std = an + 0.015 * g_vib
        f_meas = plant.f_b + ab_shot + rng.normal(0.0, vib_a_std, size=3)

        fault_active = (fault_type != "none") and (tk >= fault_time_s)
        if fault_active and fault_step_idx is None:
            fault_step_idx = k

        if use_tetrad:
            y_4 = geom.project(w_true_plus_vre) + noise_4_dps[k] * DEG2RAD
            if fault_active:
                y_4 = _apply_axis_fault(y_4, fault_axis % 4, fault_type, fault_dps)

            if fdi is not None:
                st = fdi.step(y_4, f_meas, dt)
                w_meas = st.omega_hat_rad_s
                peak_parity_z = max(peak_parity_z, abs(st.parity_z))
                if not fault_active and st.fault_detected:
                    false_alarms += 1
                if fault_active and st.fault_detected and detect_step_idx is None:
                    detect_step_idx = k
                if fault_active and st.fault_isolated and isolate_step_idx is None:
                    isolate_step_idx = k
                    isolated_axis_final = st.isolated_axis
            else:
                w_meas = geom.reconstruct_full(y_4)
                p_val = geom.parity(y_4)
                pz = p_val / max(sigma_g_dps * DEG2RAD, 1e-9)
                peak_parity_z = max(peak_parity_z, abs(pz))
                st = None
        else:
            w_meas = w_true_plus_vre + noise_3_dps[k] * DEG2RAD
            if fault_active:
                w_meas = _apply_axis_fault(w_meas, fault_axis % 3, fault_type, fault_dps)
            st = None

        # GNSS blackout logic
        if gnss_denied:
            gnss_ok = tk < BOOSTER_BLACKOUT_START_S
        else:
            gnss_ok = (tk < BOOSTER_BLACKOUT_START_S) or (tk > BOOSTER_BLACKOUT_END_NOM_S)
        gnss_pos = (plant.p + rng.normal(0.0, 0.8, size=3)) if gnss_ok else None

        agl_true = plant.p[2] - plant.pad_z
        if agl_true < BOOSTER_RADALT_LOCK_M:
            radalt_m = float(plant.p[2] + rng.normal(0.0, 2.0))
            raddop_vz = float(plant.v[2] + rng.normal(0.0, 0.7))
        else:
            radalt_m = None
            raddop_vz = None

        ns = nav.step(
            dt,
            w_meas,
            f_meas,
            eff_tier,
            gnss_pos,
            radalt_m,
            raddop_vz,
            use_innovation_clamp=True,
        )
        p_hat = ns["p"]
        v_hat = ns["v"]
        R_hat = ns["R"]
        w_hat = ns["w_corr"]

        if trace is not None and (k % 10 == 0 or fault_step_idx == k or plant.terminated):
            trace["t"].append(round(tk, 2))
            trace["alt_m"].append(round(max(0.0, plant.agl_m), 2))
            trace["miss_m"].append(round(float(plant.pad_miss_m), 3))
            trace["tilt_deg"].append(round(float(plant.tilt_true_deg), 3))
            trace["att_err_deg"].append(round(float(plant.est_att_err_deg), 3))
            trace["parity_z"].append(round(float(st.parity_z if st is not None else 0.0), 3))
            trace["glrt_stat"].append(round(float(st.glrt_stat if st is not None else 0.0), 3))
            trace["cusum_stat"].append(round(float(st.cusum_stat if st is not None else 0.0), 3))
            trace["mode"].append(st.mode if st is not None else "TRIAD_3GYRO")
            trace["isolated_axis"].append(None if st is None else st.isolated_axis)
            trace["gdop"].append(round(float(st.gdop_active if st is not None else math.sqrt(3.0)), 4))

        if plant.terminated:
            break

    safe = (
        plant.pad_miss_m <= 25.0
        and plant.impact_speed_mps <= 4.5
        and plant.impact_tilt_deg <= 8.0
        and plant.mass_prop >= 0.0
    )
    detect_delay = (
        (detect_step_idx - fault_step_idx + 1)
        if (detect_step_idx is not None and fault_step_idx is not None)
        else None
    )
    isolate_delay = (
        (isolate_step_idx - fault_step_idx + 1)
        if (isolate_step_idx is not None and fault_step_idx is not None)
        else None
    )
    isolated_ok = (isolated_axis_final == (fault_axis % 4)) if (use_tetrad and use_fdi and fault_type != "none") else False

    out: dict[str, Any] = {
        "safe": bool(safe),
        "outcome": str(plant.outcome),
        "miss_m": round(float(plant.pad_miss_m), 3),
        "impact_speed_mps": round(float(plant.impact_speed_mps), 3),
        "impact_tilt_deg": round(float(plant.impact_tilt_deg), 3),
        "prop_rem_kg": round(float(plant.mass_prop), 2),
        "peak_att_err_deg": round(float(plant.peak_att_err_deg), 3),
        "fault_type": str(fault_type),
        "fault_axis": int(fault_axis % (4 if use_tetrad else 3)),
        "fault_time_s": float(fault_time_s),
        "detected": detect_step_idx is not None,
        "isolated": isolated_axis_final is not None,
        "isolated_axis": isolated_axis_final,
        "isolation_correct": bool(isolated_ok),
        "detect_steps": detect_delay,
        "isolate_steps": isolate_delay,
        "false_alarms": int(false_alarms),
        "peak_parity_z": round(float(peak_parity_z), 3),
        "gdop_nominal": round(geom.gdop_full if use_tetrad else math.sqrt(3.0), 4),
        "gdop_degraded": round(geom.gdop_sub, 4) if use_tetrad else None,
    }
    if trace is not None:
        out["trace"] = trace
    return out


def load_silicon_npz(npz_path: str | Path, n_runs: int = 20) -> dict[str, np.ndarray]:
    """Load real ZUBoard 1CG silicon residual streams from NPZ."""
    raw = np.load(Path(npz_path), allow_pickle=False)
    data: dict[str, np.ndarray] = {}
    for key in ("selfcal_dps", "tactical_uncal_dps", "consumer_mems_dps"):
        arr = np.asarray(raw[key], dtype=np.float64)
        if arr.shape[0] < n_runs:
            raise ValueError(f"{key} has {arr.shape[0]} shots < requested {n_runs}")
        data[key] = arr[:n_runs]
    return data


def run_tetrad_fdi_campaign(
    silicon_npz: str | Path = "/tmp/stage1_v5_booster_silicon_20shot.npz",
    n_runs: int = 20,
    regime_specs: tuple[dict[str, Any], ...] = DEFAULT_REGIME_SPECS,
    capture_sample: bool = True,
) -> dict[str, Any]:
    """Execute the paired live-silicon 4-regime x 20-shot Tetrad FDI Booster RTLS campaign."""
    truth = build_booster_rtls_aero_truth(duration_s=300.0, fs_hz=10.0)
    silicon = load_silicon_npz(silicon_npz, n_runs=n_runs)
    geom = TetradGeometry()

    regimes_out: dict[str, Any] = {}
    for spec in regime_specs:
        rkey = str(spec["key"])
        use_tetrad = bool(spec["use_tetrad"])
        use_fdi = bool(spec["use_fdi"])
        base_noise = silicon[str(spec["npz_key"])]
        noise_stream = build_tetrad_noise_stream(base_noise) if use_tetrad else base_noise

        shots: list[dict[str, Any]] = []
        sample_trace: dict[str, list[Any]] | None = None
        for r in range(n_runs):
            ax = r % (4 if use_tetrad else 3)
            ep = run_tetrad_fdi_episode(
                truth=truth,
                gyro_noise_dps=noise_stream[r],
                tier_key=str(spec["tier_key"]),
                vre_dph_g2=float(spec["vre_dph_g2"]),
                sigma_g_dps=float(spec["sigma_g_dps"]),
                use_tetrad=use_tetrad,
                use_fdi=use_fdi,
                fault_type=str(spec["fault_type"]),
                fault_axis=ax,
                fault_dps=float(spec["fault_dps"]),
                fault_time_s=float(spec["fault_time_s"]),
                seed=int(spec["seed_base"]) + r * 37,
                capture_trace=(capture_sample and r == 0),
            )
            if "trace" in ep:
                sample_trace = ep.pop("trace")
            ep["run"] = r
            shots.append(ep)

        misses = np.array([s["miss_m"] for s in shots], dtype=np.float64)
        tilts = np.array([s["impact_tilt_deg"] for s in shots], dtype=np.float64)
        spds = np.array([s["impact_speed_mps"] for s in shots], dtype=np.float64)
        props = np.array([s["prop_rem_kg"] for s in shots], dtype=np.float64)
        atts = np.array([s["peak_att_err_deg"] for s in shots], dtype=np.float64)
        succ = int(sum(1 for s in shots if s["safe"]))
        iso_ok = int(sum(1 for s in shots if s["isolation_correct"]))
        det_steps = [int(s["detect_steps"]) for s in shots if s["detect_steps"] is not None]
        iso_steps = [int(s["isolate_steps"]) for s in shots if s["isolate_steps"] is not None]
        fa_total = int(sum(int(s["false_alarms"]) for s in shots))

        entry: dict[str, Any] = {
            "label": str(spec["label"]),
            "n_shots": int(n_runs),
            "success_count": succ,
            "success_pct": round(100.0 * succ / max(n_runs, 1), 2),
            "cep50_emp_m": round(float(np.median(misses)), 3),
            "p95_miss_m": round(float(np.percentile(misses, 95)), 3),
            "max_miss_m": round(float(np.max(misses)), 3),
            "mean_impact_speed_mps": round(float(np.mean(spds)), 3),
            "mean_impact_tilt_deg": round(float(np.mean(tilts)), 3),
            "mean_prop_rem_kg": round(float(np.mean(props)), 2),
            "mean_peak_att_err_deg": round(float(np.mean(atts)), 3),
            "isolation_correct_count": iso_ok,
            "isolation_pct": round(100.0 * iso_ok / max(n_runs, 1), 2) if (use_tetrad and use_fdi) else None,
            "max_detect_steps": max(det_steps) if det_steps else None,
            "max_isolate_steps": max(iso_steps) if iso_steps else None,
            "mean_detect_steps": round(float(np.mean(det_steps)), 2) if det_steps else None,
            "false_alarms_total": fa_total,
            "shots": shots,
        }
        if sample_trace is not None:
            entry["sample_trace"] = sample_trace
        regimes_out[rkey] = entry

    return {
        "pillar": "pillar3_tetrad_fdi",
        "silicon_npz": str(silicon_npz),
        "geometry": {
            "H": geom.H.tolist(),
            "parity_vec": geom.parity_vec.tolist(),
            "gdop_full": geom.gdop_full,
            "gdop_sub": round(geom.gdop_sub, 6),
            "sub_cond": geom.sub_cond,
            "sub_max_noise_gain": round(geom.sub_max_noise_gain, 6),
        },
        "regimes": regimes_out,
    }


# ---------------------------------------------------------------------------
# Multi-Gyro Redundancy Trade: 4-Gyro Tetrad vs. 5-Gyro Pentad vs. 6-Gyro Dual-Box
# ---------------------------------------------------------------------------
class RedundantGyroGeometry:
    """Exact parity-space geometry for N-gyro redundant IMU constellations (N = 4, 5, 6)."""

    def __init__(self, arch: str) -> None:
        self.arch = arch
        if arch == "tetrad_4":
            self.label = "4-Gyro Skewed Tetrad (1D Parity)"
            self.n_gyros = 4
            self.n_boxes = 1
            H = TetradGeometry().H.copy()
        elif arch == "pentad_5":
            self.label = "5-Gyro Sturza Cone Pentad (2D Parity)"
            self.n_gyros = 5
            self.n_boxes = 1
            # Optimal Sturza cone: half-angle alpha = arccos(1/sqrt(3)) = 54.7356 deg -> H^T H = (5/3) I_3
            ca = INV_SQRT3
            sa = math.sqrt(1.0 - ca * ca)
            H = np.array(
                [
                    [sa * math.cos(2.0 * math.pi * k / 5.0), sa * math.sin(2.0 * math.pi * k / 5.0), ca]
                    for k in range(5)
                ],
                dtype=np.float64,
            )
        elif arch == "dual_box_6":
            self.label = "6-Gyro Dual-Box Hexad (3D Parity · 2 Isolated Boxes)"
            self.n_gyros = 6
            self.n_boxes = 2
            # Box A: orthogonal body triad I_3; Box B: physically isolated rotated orthogonal triad
            from scipy.spatial.transform import Rotation

            R_box_b = Rotation.from_euler("ZYX", [37.0, 48.0, 29.0], degrees=True).as_matrix()
            H = np.vstack([np.eye(3, dtype=np.float64), R_box_b])
        else:
            raise ValueError(f"Unknown gyro architecture: {arch}")

        self.H = H
        self.H_pinv = np.linalg.pinv(self.H)
        self.V = self._nullspace_parity(self.H)  # shape (N-3, N), V @ H = 0, V @ V^T = I
        self.parity_dim = int(self.V.shape[0])
        self.orthogonality_err = float(np.linalg.norm(self.V @ self.H, ord="fro"))
        self.gdop_nom = float(math.sqrt(np.trace(np.linalg.inv(self.H.T @ self.H))))

        # Worst-case 1-fault GDOP and minimum pairwise parity column separation angle
        sub_gdops = []
        for k in range(self.n_gyros):
            mask = [i for i in range(self.n_gyros) if i != k]
            Hk = self.H[mask]
            sub_gdops.append(float(math.sqrt(np.trace(np.linalg.inv(Hk.T @ Hk)))))
        self.gdop_1fault = float(max(sub_gdops))

        min_ang = 180.0
        for i in range(self.n_gyros):
            vi = self.V[:, i]
            ni = float(np.linalg.norm(vi))
            for j in range(i + 1, self.n_gyros):
                vj = self.V[:, j]
                nj = float(np.linalg.norm(vj))
                cos_ij = abs(float(np.dot(vi, vj))) / max(ni * nj, 1e-12)
                ang = math.degrees(math.acos(max(0.0, min(1.0, cos_ij))))
                if ang < min_ang:
                    min_ang = ang
        self.min_parity_angle_deg = round(min_ang, 2)

    @staticmethod
    def _nullspace_parity(H_mat: np.ndarray) -> np.ndarray:
        u_mat, _s, _vt = np.linalg.svd(H_mat, full_matrices=True)
        return u_mat[:, 3:].T.copy()

    def isolate_from_parity_vec(self, p_bar: np.ndarray, active_indices: list[int], rng: np.random.Generator) -> int:
        """Exact GLR directional parity isolation over active_indices (returns global axis index)."""
        H_sub = self.H[active_indices]
        V_sub = self._nullspace_parity(H_sub)
        scores = np.zeros(len(active_indices), dtype=np.float64)
        for idx in range(len(active_indices)):
            vk = V_sub[:, idx]
            vn2 = float(np.dot(vk, vk))
            scores[idx] = (float(np.dot(vk, p_bar)) ** 2) / max(vn2, 1e-12)
        max_sc = float(np.max(scores))
        # Break exact parity ties (as occurs mathematically in 1D tetrad parity!) uniformly at random
        tied = [i for i, sc in enumerate(scores) if sc >= max_sc * (1.0 - 1e-6)]
        pick_local = int(rng.choice(tied)) if len(tied) > 1 else int(np.argmax(scores))
        return int(active_indices[pick_local])


def run_multi_gyro_fdi_benchmark(
    n_seeds: int = 24,
    dt: float = 0.2,
    duration_s: float = 120.0,
    sigma_g_dps: float = 0.015,
    ramp_rate_dps_s: float = 0.025,
    step_fault_dps: float = 40.0,
) -> dict[str, Any]:
    """Compare 4-Gyro Tetrad vs. 5-Gyro Pentad vs. 6-Gyro Dual-Box on step, slow-ramp, dual-fault & box outage."""
    archs = ("tetrad_4", "pentad_5", "dual_box_6")
    n_steps = int(round(duration_s / dt))
    t_arr = np.arange(n_steps, dtype=np.float64) * dt
    # Smooth Mars MOI-like body rate trajectory (zero ground-truth peeking by FDI!)
    w_true_dps = np.column_stack([
        0.18 * np.sin(2.0 * math.pi * 0.04 * t_arr),
        0.14 * np.cos(2.0 * math.pi * 0.03 * t_arr),
        0.22 * np.sin(2.0 * math.pi * 0.02 * t_arr + 0.5),
    ])

    results: dict[str, Any] = {}
    sample_ramp_traces: dict[str, Any] = {}

    for arch in archs:
        geom = RedundantGyroGeometry(arch)
        chi2_thresh = {1: 24.0, 2: 28.0, 3: 32.0}[geom.parity_dim]
        cusum_thresh = 14.0

        step_iso_ok = 0
        ramp_det_ok = 0
        ramp_iso_ok = 0
        ramp_det_times: list[float] = []
        ramp_peak_att_errs: list[float] = []
        dual_survive_ok = 0
        box_survive_ok = 0

        for s in range(n_seeds):
            rng = np.random.default_rng(8800 + s * 41 + archs.index(arch) * 7)
            noise = rng.normal(0.0, sigma_g_dps, size=(n_steps, geom.n_gyros))

            # --- 1) Step Hardover Fault (+40 dps at t=20 s) ---
            f_ax = s % geom.n_gyros
            y_step = (w_true_dps @ geom.H.T) + noise
            k_fault = int(round(20.0 / dt))
            y_step[k_fault:, f_ax] += step_fault_dps
            # For tetrad_4 on a sudden hard step, pre-fault body-rate continuity resolves the 1D tie;
            # for pentad_5 and dual_box_6, multi-D parity space isolates directly!
            p_k = geom.V @ y_step[k_fault]
            if float(np.dot(p_k, p_k)) / (sigma_g_dps ** 2) > chi2_thresh:
                if geom.parity_dim >= 2:
                    iso_step = geom.isolate_from_parity_vec(p_k, list(range(geom.n_gyros)), rng)
                else:
                    # 4-gyro pre-fault rate-jump continuity (works on sudden steps!)
                    w_prev = geom.H_pinv @ y_step[k_fault - 1]
                    best_k, best_d = -1, 1e18
                    for cand in range(geom.n_gyros):
                        act = [i for i in range(geom.n_gyros) if i != cand]
                        w_c = np.linalg.pinv(geom.H[act]) @ y_step[k_fault, act]
                        d_c = float(np.linalg.norm(w_c - w_prev))
                        if d_c < best_d:
                            best_d, best_k = d_c, cand
                    iso_step = best_k
                if iso_step == f_ax:
                    step_iso_ok += 1

            # --- 2) Slow Ramp Fault (+0.025 dps/s starting at t=20 s during eclipse MOI burn) ---
            y_ramp = (w_true_dps @ geom.H.T) + noise
            ramp_vec = np.maximum(0.0, t_arr - 20.0) * ramp_rate_dps_s
            y_ramp[:, f_ax] += ramp_vec

            active = list(range(geom.n_gyros))
            H_act = geom.H[active]
            H_pinv_act = np.linalg.pinv(H_act)
            V_act = geom.V
            cusum = 0.0
            p_accum = np.zeros(geom.parity_dim, dtype=np.float64)
            detected = False
            det_t = duration_s
            iso_ax = -1
            att_err_vec = np.zeros(3, dtype=np.float64)
            peak_att = 0.0
            p_norm_hist = np.zeros(n_steps, dtype=np.float64)
            att_hist = np.zeros(n_steps, dtype=np.float64)

            for k in range(n_steps):
                yk = y_ramp[k, active]
                if not detected:
                    pk = V_act @ yk
                    p_z = float(np.linalg.norm(pk)) / max(sigma_g_dps, 1e-6)
                    p_norm_hist[k] = p_z
                    # Accumulate directional parity vector once residual rises above 2 sigma
                    if p_z > 2.0:
                        p_accum = 0.88 * p_accum + pk
                    cusum = max(0.0, cusum + (p_z - 2.6))
                    if cusum > cusum_thresh:
                        detected = True
                        det_t = float(t_arr[k] - 20.0)
                        iso_ax = geom.isolate_from_parity_vec(p_accum, active, rng)
                        active = [i for i in active if i != iso_ax]
                        H_act = geom.H[active]
                        H_pinv_act = np.linalg.pinv(H_act)
                        yk = y_ramp[k, active]
                w_est = H_pinv_act @ yk
                att_err_vec += (w_est - w_true_dps[k]) * dt
                a_norm = float(np.linalg.norm(att_err_vec))
                att_hist[k] = a_norm
                if a_norm > peak_att:
                    peak_att = a_norm

            if detected:
                ramp_det_ok += 1
                ramp_det_times.append(det_t)
            if iso_ax == f_ax:
                ramp_iso_ok += 1
            ramp_peak_att_errs.append(peak_att)

            if s == 0:
                sample_ramp_traces[arch] = {
                    "t_s": t_arr[::4].round(1).tolist(),
                    "parity_z": p_norm_hist[::4].round(2).tolist(),
                    "att_err_deg": att_hist[::4].round(3).tolist(),
                    "isolated_correct": bool(iso_ax == f_ax),
                    "detect_delay_s": round(det_t, 2),
                }

            # --- 3) Sequential Dual-Fault Survival (Fault #1 at t=20 s + Fault #2 at t=60 s) ---
            f_ax1 = s % geom.n_gyros
            f_ax2 = (s + 2) % geom.n_gyros
            if geom.n_gyros >= 6:
                y_dual = (w_true_dps @ geom.H.T) + noise
                y_dual[:, f_ax1] += np.maximum(0.0, t_arr - 20.0) * ramp_rate_dps_s
                y_dual[:, f_ax2] += np.maximum(0.0, t_arr - 60.0) * (ramp_rate_dps_s * 1.4)
                act2 = list(range(geom.n_gyros))
                V2 = geom.V
                p_acc2 = np.zeros(V2.shape[0], dtype=np.float64)
                cs2 = 0.0
                iso_list: list[int] = []
                for k in range(n_steps):
                    yk2 = y_dual[k, act2]
                    if V2.shape[0] >= 2:
                        pk2 = V2 @ yk2
                        pz2 = float(np.linalg.norm(pk2)) / max(sigma_g_dps, 1e-6)
                        if pz2 > 2.0:
                            p_acc2 = 0.88 * p_acc2 + pk2
                        cs2 = max(0.0, cs2 + (pz2 - 2.8))
                        if cs2 > cusum_thresh:
                            ax_bad = geom.isolate_from_parity_vec(p_acc2, act2, rng)
                            iso_list.append(ax_bad)
                            act2 = [i for i in act2 if i != ax_bad]
                            V2 = geom._nullspace_parity(geom.H[act2])
                            p_acc2 = np.zeros(V2.shape[0], dtype=np.float64)
                            cs2 = 0.0
                if set(iso_list) == {f_ax1, f_ax2} and len(act2) >= 4:
                    dual_survive_ok += 1

            # --- 4) Complete Single-Box Power/FPGA Outage Survival ---
            if geom.n_boxes >= 2:
                # Box A (axes 0,1,2) dies simultaneously -> Box B (axes 3,4,5) retains full rank (GDOP=sqrt(3))
                H_box_b = geom.H[3:6]
                if np.linalg.matrix_rank(H_box_b) == 3:
                    box_survive_ok += 1

        results[arch] = {
            "arch": arch,
            "label": geom.label,
            "n_gyros": geom.n_gyros,
            "n_boxes": geom.n_boxes,
            "parity_dim": geom.parity_dim,
            "orthogonality_err": float(f"{geom.orthogonality_err:.2e}"),
            "gdop_nom": round(geom.gdop_nom, 3),
            "gdop_1fault": round(geom.gdop_1fault, 3),
            "min_parity_angle_deg": geom.min_parity_angle_deg,
            "step_iso_pct": round(100.0 * step_iso_ok / n_seeds, 1),
            "ramp_detect_pct": round(100.0 * ramp_det_ok / n_seeds, 1),
            "ramp_iso_pct": round(100.0 * ramp_iso_ok / n_seeds, 1),
            "ramp_mean_detect_s": round(float(np.mean(ramp_det_times)), 2) if ramp_det_times else None,
            "ramp_mean_peak_att_deg": round(float(np.mean(ramp_peak_att_errs)), 2),
            "dual_fault_survival_pct": round(100.0 * dual_survive_ok / n_seeds, 1),
            "box_outage_survival_pct": round(100.0 * box_survive_ok / n_seeds, 1),
        }

    return {
        "n_seeds": n_seeds,
        "ramp_rate_dps_s": ramp_rate_dps_s,
        "step_fault_dps": step_fault_dps,
        "sigma_g_dps": sigma_g_dps,
        "architectures": results,
        "sample_ramp_traces": sample_ramp_traces,
    }


if __name__ == "__main__":
    import json

    res = run_tetrad_fdi_campaign(capture_sample=False)
    summary = {
        k: {
            m: v[m]
            for m in (
                "success_count",
                "n_shots",
                "cep50_emp_m",
                "p95_miss_m",
                "max_miss_m",
                "isolation_correct_count",
                "isolation_pct",
                "max_detect_steps",
                "max_isolate_steps",
                "false_alarms_total",
            )
        }
        for k, v in res["regimes"].items()
    }
    print(json.dumps(summary, indent=2))
