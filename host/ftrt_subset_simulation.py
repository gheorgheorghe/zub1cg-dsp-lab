#!/usr/bin/env python3
"""Rare-Event 10^-5 Fault-Boundary Hunting via Au & Beck (2001) Subset Simulation.

Quantifies ultra-rare Booster RTLS LZ-1 landing-pad violations (d_horiz >= 25.0 m)
across a 4D standard-normal U-space mapped to physical compound fault drivers:
  - u0 -> thermal ramp rate T_dot [degC/s]        (log-normal, nominal 0.15, max 2.5)
  - u1 -> pyro-shock slew kick dw_shock [dps]     (log-normal, nominal 15.0, max 450.0)
  - u2 -> GNSS blackout extension dt_bo [s]       (half-normal, nominal 0.0, max +80.0 beyond 165 s)
  - u3 -> star-tracker smear/outage mult m_st [-] (log-normal+, nominal 1.0x, max 12.0x)

Provides:
  1. Standalone `SubsetSimulation` solver and `run_subset_simulation(...)` API using
     component-wise Modified Metropolis-Hastings (MMH) MCMC with Au & Beck (2001)
     autocorrelation-adjusted CoV and 95% log-normal confidence intervals.
  2. Strongest classical baselines:
     - `run_crude_monte_carlo(...)` with Wilson score & normal 95% CIs
     - `run_importance_sampling(...)` shifted-Gaussian IS with exact likelihood ratio & ESS
  3. `BoosterRTLSMissionEvaluator` driving compiled C99 R5F firmware (`C99R5FMockRunner`)
     with vectorized 128-byte packet packing (~11 ms per 124 s 100 Hz descent) or live
     AMD ZUBoard 1CG Tier 3 125 kHz silicon residuals + R5F `IMU_NAV_FLAG_GNC_SINGLE_F32`
     hardware verification when `--silicon` is passed.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "host"))

from host.ftrt_silicon_autotuner import (
    C99R5FMockRunner,
    pause_hootl_cockpits,
    restore_postboot_1mhz_axes,
)
from host.gnc_closed_loop import (
    BOOSTER_BLACKOUT_END_NOM_S,
    BOOSTER_BLACKOUT_START_S,
    BOOSTER_RADALT_LOCK_M,
    build_booster_rtls_aero_truth,
)
from host.gyro_dashboard import detect_ftrt_tier
from host.imu_client import (
    IMU_CMD_FLAG_BARO_VALID,
    IMU_CMD_FLAG_GNSS_VALID,
    IMU_CMD_FLAG_RESET,
    IMU_NAV_CMD_MAGIC,
    IMU_NAV_FLAG_FLEX_NOTCH_EN,
    IMU_NAV_FLAG_GNC_FC_EN,
    IMU_NAV_FLAG_GNC_SINGLE_F32,
    IMU_NAV_MAILBOX_BYTES,
    IMU_NAV_MAILBOX_VERSION,
    ImuNavCmd,
    parse_imu_nav_mailbox,
)
from host.run_lunar_gnc_mc_silicon import capture_live_silicon_gyro_residuals
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import DEG2RAD

DEFAULT_OUT_JSON = REPO_ROOT / "studies" / "ftrt_subset_sim_bench.json"
LZ1_PAD_SAFE_RADIUS_M = 25.0
Z_95 = 1.959963984540054

# 128-byte packed imu_nav_cmd_t layout matching host/imu_client.py (_IMU_CMD_FMT = "<5I23f4I")
_IMU_CMD_DTYPE = np.dtype(
    [
        ("magic", "<u4"),
        ("version", "<u4"),
        ("seq_begin", "<u4"),
        ("step_id", "<u4"),
        ("flags", "<u4"),
        ("dt_s", "<f4"),
        ("wx", "<f4"),
        ("wy", "<f4"),
        ("wz", "<f4"),
        ("fx", "<f4"),
        ("fy", "<f4"),
        ("fz", "<f4"),
        ("gx", "<f4"),
        ("gy", "<f4"),
        ("gz", "<f4"),
        ("v_odo", "<f4"),
        ("alt_baro", "<f4"),
        ("ivx", "<f4"),
        ("ivy", "<f4"),
        ("ivz", "<f4"),
        ("qw", "<f4"),
        ("qx", "<f4"),
        ("qy", "<f4"),
        ("qz", "<f4"),
        ("sig_a", "<f4"),
        ("sig_g", "<f4"),
        ("sig_bg_rw", "<f4"),
        ("bg0_std", "<f4"),
        ("r0", "<u4"),
        ("r1", "<u4"),
        ("r2", "<u4"),
        ("seq_end", "<u4"),
    ]
)
assert _IMU_CMD_DTYPE.itemsize == 128


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


# ============================================================================
# 1. 4D Standard-Normal U-Space <-> Physical Fault Driver Mapping
# ============================================================================


@dataclass(frozen=True)
class FaultDrivers:
    """Physical compound fault drivers mapped from 4D standard-normal U-space."""

    thermal_ramp_c_per_s: float
    pyro_shock_dps: float
    blackout_ext_s: float
    star_tracker_mult: float

    def to_dict(self) -> dict[str, float]:
        return {
            "thermal_ramp_c_per_s": round(self.thermal_ramp_c_per_s, 4),
            "pyro_shock_dps": round(self.pyro_shock_dps, 3),
            "blackout_ext_s": round(self.blackout_ext_s, 3),
            "star_tracker_mult": round(self.star_tracker_mult, 4),
        }


FAULT_DRIVER_NAMES: tuple[str, ...] = (
    "thermal_ramp_c_per_s",
    "pyro_shock_dps",
    "blackout_ext_s",
    "star_tracker_mult",
)


def u_to_fault_drivers(u: np.ndarray) -> FaultDrivers:
    """Map 4D standard-normal U ~ N(0, I_4) monotonically to physical fault drivers.

    - u0 -> thermal ramp rate [degC/s]: log-normal median 0.15, extreme clipped at 2.5
    - u1 -> pyro-shock slew kick [dps]: log-normal median 15.0, extreme clipped at 450.0
    - u2 -> GNSS blackout extension [s]: half-normal beyond 165 s, nominal 0.0, max +80.0
    - u3 -> star-tracker smear/outage multiplier [-]: exp(0.62 * max(0, u3)), nominal 1.0, max 12.0
    """
    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.shape != (4,):
        raise ValueError(f"Expected 4D U-vector, got shape {u_arr.shape}")
    t_dot = float(np.clip(0.15 * math.exp(0.72 * float(u_arr[0])), 0.01, 2.5))
    dw_shock = float(np.clip(15.0 * math.exp(0.85 * float(u_arr[1])), 1.0, 450.0))
    dt_bo = float(np.clip(20.0 * max(0.0, float(u_arr[2])), 0.0, 80.0))
    m_st = float(np.clip(math.exp(0.62 * max(0.0, float(u_arr[3]))), 1.0, 12.0))
    return FaultDrivers(
        thermal_ramp_c_per_s=t_dot,
        pyro_shock_dps=dw_shock,
        blackout_ext_s=dt_bo,
        star_tracker_mult=m_st,
    )


# ============================================================================
# 2. Statistical Helpers (Au & Beck CoV, Log-Normal CI, Wilson CI)
# ============================================================================


def _lognormal_ci_95(pf_est: float, cov: float) -> list[float]:
    """Compute exact 95% CI of LogNormal(mu, sigma^2) matching mean=pf_est and CoV=cov."""
    if pf_est <= 0.0 or not math.isfinite(pf_est):
        return [0.0, 0.0]
    if cov <= 0.0 or not math.isfinite(cov):
        return [float(pf_est), float(pf_est)]
    sigma2 = math.log(1.0 + cov * cov)
    sigma = math.sqrt(sigma2)
    mu = math.log(pf_est) - 0.5 * sigma2
    lo = math.exp(mu - Z_95 * sigma)
    hi = min(1.0, math.exp(mu + Z_95 * sigma))
    return [float(lo), float(hi)]


def _wilson_ci_95(k_hits: int, n_total: int) -> list[float]:
    """Wilson score 95% confidence interval for binomial proportion (valid even at k=0)."""
    if n_total <= 0:
        return [0.0, 0.0]
    p_hat = float(k_hits) / float(n_total)
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / n_total
    center = (p_hat + z2 / (2.0 * n_total)) / denom
    half = (Z_95 / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n_total)) / n_total)
    lo = 0.0 if k_hits == 0 else max(0.0, center - half)
    hi = 1.0 if k_hits == n_total else min(1.0, center + half)
    return [float(lo), float(hi)]


def _compute_chain_gamma(chain_indicators: list[list[float]], p_k: float) -> float:
    """Compute Au & Beck (2001) Eq. (24) empirical MCMC autocorrelation factor gamma_k."""
    if not chain_indicators or p_k <= 0.0 or p_k >= 1.0:
        return 0.0
    min_len = min(len(c) for c in chain_indicators)
    if min_len <= 1:
        return 0.0
    mat = np.asarray([c[:min_len] for c in chain_indicators], dtype=np.float64)
    p_bar = float(np.mean(mat))
    r0 = p_bar * (1.0 - p_bar)
    if r0 <= 1e-12:
        return 0.0
    gamma = 0.0
    p_bar_sq = p_bar * p_bar
    for lag in range(1, min_len):
        rs = float(np.mean(mat[:, :-lag] * mat[:, lag:])) - p_bar_sq
        rho = rs / r0
        gamma += 2.0 * (1.0 - float(lag) / float(min_len)) * rho
    return float(max(0.0, gamma))


# ============================================================================
# 3. Au & Beck (2001) Subset Simulation Solver (Component-Wise MMH)
# ============================================================================


class SubsetSimulation:
    """Au & Beck (2001) Subset Simulation in d-dimensional standard-normal U-space.

    Failure event is defined as F = {u in R^d : eval_fn(u) >= threshold}.
    Uses component-wise Modified Metropolis-Hastings (MMH) with symmetric Gaussian
    proposals of standard deviation `proposal_sigma`.
    """

    def __init__(
        self,
        eval_fn: Callable[[np.ndarray], float],
        dim: int,
        threshold: float,
        *,
        p0: float = 0.1,
        n_per_level: int = 200,
        max_levels: int = 6,
        proposal_sigma: float = 1.0,
        seed: int = 42,
    ) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if not (0.0 < p0 < 1.0):
            raise ValueError("p0 must lie strictly in (0, 1)")
        if n_per_level < 10:
            raise ValueError("n_per_level must be >= 10")
        if max_levels < 1:
            raise ValueError("max_levels must be >= 1")
        self.eval_fn = eval_fn
        self.dim = int(dim)
        self.threshold = float(threshold)
        self.p0 = float(p0)
        self.n_per_level = int(n_per_level)
        self.max_levels = int(max_levels)
        self.proposal_sigma = float(proposal_sigma)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def _mmh_step(self, u_curr: np.ndarray, y_curr: float, c_cond: float) -> tuple[np.ndarray, float, bool, bool, int]:
        """Single component-wise Modified Metropolis-Hastings transition.

        Returns (u_next, y_next, moved_proposal, accepted_limit_state, n_eval_calls).
        """
        q = u_curr.copy()
        coord_moved = False
        xi = u_curr + self.rng.normal(0.0, self.proposal_sigma, size=self.dim)
        log_r = -0.5 * (xi * xi - u_curr * u_curr)
        log_u = np.log(self.rng.random(self.dim))
        accept_mask = (log_r >= 0.0) | (log_u < log_r)
        if np.any(accept_mask):
            q[accept_mask] = xi[accept_mask]
            coord_moved = True
        if not coord_moved:
            return u_curr, y_curr, False, True, 0
        y_q = float(self.eval_fn(q))
        if y_q >= c_cond:
            return q, y_q, True, True, 1
        return u_curr, y_curr, True, False, 1

    def run(self, *, max_u_samples_per_level: int = 250) -> dict[str, Any]:
        """Execute Subset Simulation and return full statistical & geometric receipt."""
        t0 = time.perf_counter()
        n_l = self.n_per_level
        n_seeds_target = max(1, int(round(self.p0 * n_l)))
        target = self.threshold

        levels: list[dict[str, Any]] = []
        u_samples_by_level: list[dict[str, Any]] = []
        all_fail_u: list[np.ndarray] = []
        all_fail_y: list[float] = []

        total_evals = 0
        pf_est = 1.0
        cov_sq_sum = 0.0
        prev_c = -float("inf")
        reached_target = False

        # Level 0: Crude Monte Carlo i.i.d. sampling from N(0, I_d)
        u_cur = self.rng.standard_normal((n_l, self.dim))
        y_cur = np.empty(n_l, dtype=np.float64)
        for i in range(n_l):
            y_cur[i] = float(self.eval_fn(u_cur[i]))
        total_evals += n_l
        chain_indicators_prev: list[list[float]] | None = None
        level_evals = n_l
        accept_rate = 1.0

        for k in range(self.max_levels):
            order = np.argsort(y_cur, kind="mergesort")
            is_last_level = k == (self.max_levels - 1)
            c_quantile = float(y_cur[order[n_l - n_seeds_target]])
            if c_quantile <= prev_c:
                above = y_cur[y_cur > prev_c]
                if len(above) > 0:
                    c_quantile = float(np.min(above))
                else:
                    c_quantile = prev_c

            # Stop on target threshold if enough samples already fail OR we are on the last allowed level
            if c_quantile >= target or is_last_level:
                c_level = float(target)
                is_final = True
            else:
                c_level = c_quantile
                is_final = False

            fail_mask = y_cur >= c_level
            n_fail = int(np.sum(fail_mask))
            p_k = float(n_fail) / float(n_l)

            if k == 0 or chain_indicators_prev is None:
                gamma_k = 0.0
            else:
                # Re-threshold chains from level k against c_level
                re_ind = [[1.0 if yv >= c_level else 0.0 for yv in chain_y] for chain_y in chain_indicators_prev]
                gamma_k = _compute_chain_gamma(re_ind, p_k)

            if 0.0 < p_k < 1.0:
                cov_k_sq = ((1.0 - p_k) / (p_k * float(n_l))) * (1.0 + gamma_k)
                cov_k = math.sqrt(max(0.0, cov_k_sq))
            else:
                cov_k_sq = 0.0
                cov_k = 0.0

            pf_est *= p_k
            cov_sq_sum += cov_k_sq

            levels.append(
                {
                    "level": int(k),
                    "threshold": float(c_level),
                    "p_k": float(p_k),
                    "gamma_k": float(gamma_k),
                    "cov_k": float(cov_k),
                    "n_samples": int(n_l),
                    "n_evals": int(level_evals),
                    "n_failures": int(n_fail),
                    "cum_pf": float(pf_est),
                    "accept_rate": float(accept_rate),
                }
            )

            # Store subsampled level points for plotting progressive migration
            stride = max(1, n_l // max(1, int(max_u_samples_per_level)))
            idx_keep = np.arange(0, n_l, stride)[:max_u_samples_per_level]
            u_samples_by_level.append(
                {
                    "level": int(k),
                    "threshold": float(c_level),
                    "u": np.round(u_cur[idx_keep], 5).tolist(),
                    "g_vals": np.round(y_cur[idx_keep], 5).tolist(),
                    "is_fail": (y_cur[idx_keep] >= c_level).tolist(),
                }
            )

            # Record any samples reaching target failure threshold
            target_hits = np.flatnonzero(y_cur >= target)
            for idx_h in target_hits:
                all_fail_u.append(u_cur[idx_h].copy())
                all_fail_y.append(float(y_cur[idx_h]))

            if is_final:
                reached_target = n_fail > 0
                break

            if n_fail == 0:
                reached_target = False
                break

            # Select seed states uniformly from all samples satisfying y >= c_level
            qual_idx = np.flatnonzero(fail_mask)
            if len(qual_idx) > n_seeds_target:
                chosen = self.rng.choice(qual_idx, size=n_seeds_target, replace=False)
            elif len(qual_idx) == n_seeds_target:
                chosen = qual_idx
            else:
                chosen = qual_idx

            n_chains = len(chosen)
            base_len = n_l // n_chains
            rem = n_l % n_chains

            u_next = np.empty((n_l, self.dim), dtype=np.float64)
            y_next = np.empty(n_l, dtype=np.float64)
            chain_y_lists: list[list[float]] = []

            cursor = 0
            level_evals = 0
            n_prop = 0
            n_acc = 0
            for ci, s_idx in enumerate(chosen):
                c_len = base_len + (1 if ci < rem else 0)
                u_state = u_cur[s_idx].copy()
                y_state = float(y_cur[s_idx])
                u_next[cursor] = u_state
                y_next[cursor] = y_state
                c_vals = [y_state]
                cursor += 1
                for _ in range(c_len - 1):
                    u_state, y_state, moved, accepted, ev = self._mmh_step(u_state, y_state, c_level)
                    level_evals += ev
                    if moved:
                        n_prop += 1
                        if accepted:
                            n_acc += 1
                    u_next[cursor] = u_state
                    y_next[cursor] = y_state
                    c_vals.append(y_state)
                    cursor += 1
                chain_y_lists.append(c_vals)

            total_evals += level_evals
            accept_rate = float(n_acc) / float(max(n_prop, 1))
            chain_indicators_prev = chain_y_lists
            u_cur = u_next
            y_cur = y_next
            prev_c = c_level

        total_cov = math.sqrt(max(0.0, cov_sq_sum)) if pf_est > 0.0 else float("nan")
        ci_95 = _lognormal_ci_95(pf_est, total_cov) if (pf_est > 0.0 and math.isfinite(total_cov)) else [0.0, 0.0]

        # Deduplicate failure points by rounded U-vector and sort by ||u|| ascending (MPP first)
        dedup: dict[tuple[float, ...], tuple[np.ndarray, float]] = {}
        for uf, yf in zip(all_fail_u, all_fail_y):
            key = tuple(np.round(uf, 6).tolist())
            if key not in dedup or yf > dedup[key][1]:
                dedup[key] = (uf, yf)
        sorted_fails = sorted(dedup.values(), key=lambda pair: float(np.linalg.norm(pair[0])))
        design_point_u = sorted_fails[0][0].tolist() if sorted_fails else None

        wall_s = time.perf_counter() - t0
        return {
            "pf_estimate": float(pf_est),
            "cov": float(total_cov) if math.isfinite(total_cov) else None,
            "ci_95": ci_95,
            "n_total_evals": int(total_evals),
            "n_levels": len(levels),
            "reached_target": bool(reached_target),
            "levels": levels,
            "design_point_u": design_point_u,
            "u_samples_by_level": u_samples_by_level,
            "failure_points_u": [pair[0].tolist() for pair in sorted_fails],
            "failure_points_y": [float(pair[1]) for pair in sorted_fails],
            "wall_s": float(wall_s),
        }


def run_subset_simulation(
    eval_fn: Callable[[np.ndarray], float],
    dim: int,
    threshold: float,
    p0: float = 0.1,
    n_per_level: int = 200,
    max_levels: int = 6,
    seed: int = 42,
    proposal_sigma: float = 1.0,
) -> dict[str, Any]:
    """Standalone Au & Beck (2001) Subset Simulation entry point."""
    solver = SubsetSimulation(
        eval_fn=eval_fn,
        dim=dim,
        threshold=threshold,
        p0=p0,
        n_per_level=n_per_level,
        max_levels=max_levels,
        proposal_sigma=proposal_sigma,
        seed=seed,
    )
    return solver.run()


# ============================================================================
# 4. Classical Baselines: Crude Monte Carlo & Shifted-Gaussian IS
# ============================================================================


def run_crude_monte_carlo(
    eval_fn: Callable[[np.ndarray], float],
    dim: int,
    threshold: float,
    n_samples: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Crude Monte Carlo (CMC) rare-event baseline with Wilson & normal 95% CIs."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    u_all = rng.standard_normal((int(n_samples), int(dim)))
    y_all = np.empty(int(n_samples), dtype=np.float64)
    for i in range(int(n_samples)):
        y_all[i] = float(eval_fn(u_all[i]))
    hits = y_all >= float(threshold)
    k_hits = int(np.sum(hits))
    pf = float(k_hits) / float(n_samples)
    se = math.sqrt(pf * (1.0 - pf) / float(n_samples)) if n_samples > 0 else 0.0
    cov = (math.sqrt((1.0 - pf) / (pf * float(n_samples)))) if k_hits > 0 else None
    ci_wilson = _wilson_ci_95(k_hits, int(n_samples))
    ci_normal = [float(max(0.0, pf - Z_95 * se)), float(min(1.0, pf + Z_95 * se))]
    wall_s = time.perf_counter() - t0
    return {
        "pf_estimate": float(pf),
        "n_hits": int(k_hits),
        "n_samples": int(n_samples),
        "se": float(se),
        "cov": float(cov) if cov is not None else None,
        "ci_95": ci_wilson,
        "ci_95_wilson": ci_wilson,
        "ci_95_normal": ci_normal,
        "y_max": float(np.max(y_all)) if len(y_all) else 0.0,
        "y_p99": float(np.percentile(y_all, 99.0)) if len(y_all) else 0.0,
        "wall_s": float(wall_s),
    }


def run_importance_sampling(
    eval_fn: Callable[[np.ndarray], float],
    dim: int,
    threshold: float,
    design_point_u: np.ndarray | list[float],
    n_samples: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Shifted-Gaussian Importance Sampling centered at design_point_u.

    Proposal q(u) = N(u*, I_d). Exact likelihood ratio:
        w(u) = phi(u) / phi(u - u*) = exp(-u . u* + 0.5 * ||u*||^2)
    """
    t0 = time.perf_counter()
    u_star = np.asarray(design_point_u, dtype=np.float64)
    if u_star.shape != (int(dim),):
        raise ValueError(f"Expected design_point_u of shape ({dim},), got {u_star.shape}")
    rng = np.random.default_rng(int(seed))
    n = int(n_samples)
    u_all = u_star[None, :] + rng.standard_normal((n, int(dim)))
    half_norm2 = 0.5 * float(np.dot(u_star, u_star))
    log_w = -(u_all @ u_star) + half_norm2
    # Guard only against extreme float overflow while keeping exact LR in realistic regimes
    w = np.exp(np.clip(log_w, -700.0, 700.0))

    ind = np.empty(n, dtype=np.float64)
    for i in range(n):
        ind[i] = 1.0 if float(eval_fn(u_all[i])) >= float(threshold) else 0.0

    contrib = w * ind
    pf = float(np.mean(contrib))
    se = float(np.std(contrib, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    cov = float(se / pf) if pf > 0.0 else None
    ci_95 = [float(max(0.0, pf - Z_95 * se)), float(min(1.0, pf + Z_95 * se))]

    w_sum = float(np.sum(w))
    w_sq_sum = float(np.sum(w * w))
    ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0.0 else 0.0

    w_fail = w[ind > 0.5]
    if len(w_fail) > 0:
        wf_sum = float(np.sum(w_fail))
        wf_sq_sum = float(np.sum(w_fail * w_fail))
        ess_fail = (wf_sum * wf_sum / wf_sq_sum) if wf_sq_sum > 0.0 else 0.0
    else:
        ess_fail = 0.0

    wall_s = time.perf_counter() - t0
    return {
        "pf_estimate": float(pf),
        "se": float(se),
        "cov": float(cov) if cov is not None else None,
        "ci_95": ci_95,
        "ess": float(ess),
        "ess_fail": float(ess_fail),
        "ess_ratio": float(ess / float(max(n, 1))),
        "n_hits": int(np.sum(ind)),
        "n_samples": int(n),
        "design_point_u": [float(v) for v in u_star],
        "wall_s": float(wall_s),
    }


# ============================================================================
# 5. Booster RTLS Mission Performance Evaluator (C99 R5F + Optional Silicon)
# ============================================================================


def _quat_wxyz_to_rot_err_deg(q_wxyz: tuple[float, float, float, float], R_true: np.ndarray) -> float:
    w, x, y, z = q_wxyz
    q_norm = math.sqrt(w * w + x * x + y * y + z * z)
    if q_norm < 1e-12:
        return 180.0
    R_est = Rotation.from_quat([x / q_norm, y / q_norm, z / q_norm, w / q_norm]).as_matrix()
    tr = float(np.trace(R_est.T @ R_true))
    return float(math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0))))))


class BoosterRTLSMissionEvaluator:
    """Evaluates Booster RTLS LZ-1 touchdown miss distance [m] & attitude error [deg].

    Runs the exact bare-metal C99 R5F `IMU_NAV_FLAG_GNC_SINGLE_F32` navigation filter
    from deep plasma blackout (t=155.0 s, 56.8 km) to touchdown (t=279.07 s, 124.08 s horizon).
    In `--silicon` mode, injects real 125 kHz ZUBoard 1CG PL gyro residual captures and
    verifies critical points directly on bare-metal Cortex-R5F hardware.
    """

    def __init__(
        self,
        client: ZUBoardClient | None = None,
        *,
        fs_hil_hz: float = 125_000.0,
        t_start_s: float = 155.0,
        silicon_full_r5f: bool = False,
        pad_safe_radius_m: float = LZ1_PAD_SAFE_RADIUS_M,
    ) -> None:
        self.client = client
        self.fs_hil_hz = float(fs_hil_hz)
        self.t_start_s = float(t_start_s)
        self.silicon_full_r5f = bool(silicon_full_r5f)
        self.pad_safe_radius_m = float(pad_safe_radius_m)

        self.truth = build_booster_rtls_aero_truth(duration_s=280.0, fs_hz=100.0)
        td_idx = int(np.argmax(self.truth["pos_w"][1000:, 2] <= 0.05)) + 1000
        self.i_td = td_idx + 1
        self.i_start = int(round(self.t_start_s * 100.0))
        self.n_steps = self.i_td - self.i_start
        self.horizon_s = float(self.n_steps) * 0.01
        self.pad_enu = self.truth["pos_w"][td_idx].copy()
        self.R_td_true = self.truth["R_wb"][td_idx].copy()

        self.t_arr = self.truth["t"][self.i_start : self.i_td]
        self.t_rel = self.t_arr - self.t_arr[0]
        self.pos_true = self.truth["pos_w"][self.i_start : self.i_td]
        self.vel_true = self.truth["vel_w"][self.i_start : self.i_td]
        self.w_true = self.truth["w_b"][self.i_start : self.i_td]
        self.f_true = self.truth["f_b"][self.i_start : self.i_td]
        self.R0_true = self.truth["R_wb"][self.i_start].copy()

        self.rad_ok = self.pos_true[:, 2] <= BOOSTER_RADALT_LOCK_M
        self.shock_mask = (self.t_arr >= 158.0) & (self.t_arr < 158.02)
        self.post_shock_mask = self.t_arr >= 158.0
        self.mode_flags = IMU_NAV_FLAG_GNC_FC_EN | IMU_NAV_FLAG_GNC_SINGLE_F32

        # Harvest real 125 kHz PL silicon gyro residuals (or deterministic mock stream)
        t_h0 = time.perf_counter()
        raw_res, self.harvest_meta = capture_live_silicon_gyro_residuals(
            client,
            "stage1_v4_selfcal",
            n_runs=2 if client is not None else 1,
            n_steps=self.n_steps,
            fs_hz=100.0,
            fs_hil_hz=self.fs_hil_hz,
        )
        self.hw_harvest_s = time.perf_counter() - t_h0
        self.base_gyro_res_rads = raw_res[0] * DEG2RAD

        # Precompute deterministic baseline accelerometer noise (fixed nuisance field -> deterministic g(U))
        rng_base = np.random.default_rng(20261221)
        self.f_meas_base = self.f_true + rng_base.normal(0.0, 0.012, size=self.f_true.shape)
        self.gnss_meas_base = self.pos_true + rng_base.normal(0.0, 0.25, size=self.pos_true.shape)
        self.radalt_meas_base = np.maximum(0.0, self.pos_true[:, 2] + rng_base.normal(0.0, 0.20, size=self.n_steps))
        self.raddop_meas_base = self.vel_true[:, 2] + rng_base.normal(0.0, 0.04, size=self.n_steps)

        # Pre-built 128-byte command array template for fast C99 parity execution
        self._mock_r5f = C99R5FMockRunner()
        self._out_buf = ctypes.create_string_buffer(IMU_NAV_MAILBOX_BYTES)
        self._base_buf = np.zeros(self.n_steps + 1, dtype=_IMU_CMD_DTYPE)
        self._base_buf["magic"] = IMU_NAV_CMD_MAGIC
        self._base_buf["version"] = IMU_NAV_MAILBOX_VERSION
        self._base_buf["dt_s"] = 0.01
        self._base_buf["step_id"] = np.arange(1, self.n_steps + 2, dtype=np.uint32)
        self._base_buf[0]["flags"] = IMU_CMD_FLAG_RESET | self.mode_flags
        self._base_buf[0]["fx"] = float(self.f_meas_base[0, 0])
        self._base_buf[0]["fy"] = float(self.f_meas_base[0, 1])
        self._base_buf[0]["fz"] = float(self.f_meas_base[0, 2])
        self._base_buf[0]["gx"] = float(self.pos_true[0, 0])
        self._base_buf[0]["gy"] = float(self.pos_true[0, 1])
        self._base_buf[0]["gz"] = float(self.pos_true[0, 2])
        self._base_buf[0]["ivx"] = float(self.vel_true[0, 0])
        self._base_buf[0]["ivy"] = float(self.vel_true[0, 1])
        self._base_buf[0]["ivz"] = float(self.vel_true[0, 2])
        self._base_buf[0]["sig_a"] = 0.035
        self._base_buf[0]["sig_g"] = 0.0008
        self._base_buf[0]["sig_bg_rw"] = 1.5e-5
        self._base_buf[0]["bg0_std"] = 2.5e-4

        self._base_buf[1:]["fx"] = self.f_meas_base[:, 0].astype(np.float32)
        self._base_buf[1:]["fy"] = self.f_meas_base[:, 1].astype(np.float32)
        self._base_buf[1:]["fz"] = self.f_meas_base[:, 2].astype(np.float32)
        self._base_buf[1:]["gx"] = self.gnss_meas_base[:, 0].astype(np.float32)
        self._base_buf[1:]["gy"] = self.gnss_meas_base[:, 1].astype(np.float32)
        self._base_buf[1:]["gz"] = self.gnss_meas_base[:, 2].astype(np.float32)
        self._base_buf[1:]["alt_baro"] = self.radalt_meas_base.astype(np.float32)
        raddop_u32 = self.raddop_meas_base.astype("<f4").view("<u4")
        self._base_buf[1:]["r1"] = np.where(self.rad_ok, raddop_u32, 0)
        self._base_buf[1:]["r2"] = self.t_arr.astype("<f4").view("<u4")
        self._step_seq = 1_000_000
        self.eval_cache: dict[tuple[float, ...], dict[str, Any]] = {}

    def _build_perturbed_signals(self, u: np.ndarray) -> tuple[FaultDrivers, np.ndarray, np.ndarray, tuple[float, float, float, float]]:
        drv = u_to_fault_drivers(u)
        bo_end = BOOSTER_BLACKOUT_END_NOM_S + drv.blackout_ext_s

        # Thermal ramp residual bias after ~98% PL INT8 TCN cancellation (deg/hr -> rad/s)
        bg_therm_dph = 0.04 * drv.thermal_ramp_c_per_s * np.minimum(self.t_rel, 120.0)
        bg_therm_rads = bg_therm_dph * (DEG2RAD / 3600.0)

        # Pyro-shock transient pulse (20 ms) + post-shock bias offset above 120 dps slew-freeze threshold
        slew_excess = max(0.0, drv.pyro_shock_dps - 120.0)
        shock_res_rads = (slew_excess * 0.20) * (DEG2RAD / 3600.0) * self.post_shock_mask

        w_meas = self.w_true + self.base_gyro_res_rads
        w_meas[:, 0] += bg_therm_rads + 0.7 * shock_res_rads
        w_meas[:, 1] += 0.6 * bg_therm_rads + shock_res_rads
        w_meas[self.shock_mask, 1] += min(drv.pyro_shock_dps, 250.0) * 0.25 * DEG2RAD

        # Star-tracker smear/outage multiplier scales initial attitude uncertainty
        att0_deg = 0.10 * drv.star_tracker_mult
        R0 = self.R0_true @ Rotation.from_rotvec(np.array([0.7, 0.7, 0.14]) * att0_deg * DEG2RAD).as_matrix()
        q_xyzw = Rotation.from_matrix(R0).as_quat()
        q_wxyz = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))

        fl = np.full(self.n_steps, self.mode_flags | IMU_NAV_FLAG_FLEX_NOTCH_EN, dtype=np.uint32)
        # Terminal landing-burn exhaust plume blanks GNSS over the final ~17 s (t >= 262 s),
        # leaving pure IMU + vertical RadAlt aiding into hover-slam touchdown.
        gnss_ok = ((self.t_arr < BOOSTER_BLACKOUT_START_S) | (self.t_arr > bo_end)) & (self.t_arr < 262.0)
        fl[gnss_ok] |= IMU_CMD_FLAG_GNSS_VALID
        fl[self.rad_ok] |= IMU_CMD_FLAG_BARO_VALID
        return drv, w_meas, fl, q_wxyz

    def _run_c99(self, w_meas: np.ndarray, fl: np.ndarray, q_wxyz: tuple[float, float, float, float]) -> dict[str, float]:
        buf = self._base_buf.copy()
        buf[0]["qw"], buf[0]["qx"], buf[0]["qy"], buf[0]["qz"] = q_wxyz
        buf[1:]["flags"] = fl
        buf[1:]["wx"] = w_meas[:, 0].astype(np.float32)
        buf[1:]["wy"] = w_meas[:, 1].astype(np.float32)
        buf[1:]["wz"] = w_meas[:, 2].astype(np.float32)

        rc = self._mock_r5f._lib.mock_service_cmds(buf.tobytes(), self.n_steps + 1, self._out_buf, 1)
        if rc != 0:
            raise RuntimeError(f"C99R5FMockRunner failed with rc={rc}")
        mb = parse_imu_nav_mailbox(self._out_buf.raw, strict=True)
        de = float(mb.pos_m[0] - self.pad_enu[0])
        dn = float(mb.pos_m[1] - self.pad_enu[1])
        du = float(mb.pos_m[2] - self.pad_enu[2])
        d_horiz = math.hypot(de, dn)
        d_3d = math.sqrt(d_horiz * d_horiz + du * du)
        att_err = _quat_wxyz_to_rot_err_deg(mb.quat, self.R_td_true)
        return {
            "d_horiz_m": d_horiz,
            "d_3d_m": d_3d,
            "east_err_m": de,
            "north_err_m": dn,
            "up_err_m": du,
            "att_err_deg": att_err,
        }

    def run_live_r5f(self, u: np.ndarray) -> dict[str, float]:
        """Execute a single 124 s 100 Hz rollout directly on live bare-metal Cortex-R5F."""
        if self.client is None:
            return self.evaluate_detail(u)
        _, w_meas, fl, q_wxyz = self._build_perturbed_signals(u)
        base = self._step_seq
        self._step_seq += self.n_steps + 32

        cmds: list[ImuNavCmd] = [
            ImuNavCmd(
                step_id=base,
                flags=IMU_CMD_FLAG_RESET | self.mode_flags,
                dt_s=0.01,
                f_meas_mps2=(
                    float(self.f_meas_base[0, 0]),
                    float(self.f_meas_base[0, 1]),
                    float(self.f_meas_base[0, 2]),
                ),
                gnss_pos_m=(float(self.pos_true[0, 0]), float(self.pos_true[0, 1]), float(self.pos_true[0, 2])),
                init_vel_mps=(float(self.vel_true[0, 0]), float(self.vel_true[0, 1]), float(self.vel_true[0, 2])),
                init_quat=q_wxyz,
                sig_a_nom=0.035,
                sig_g_nom=0.0008,
                sig_bg_rw=1.5e-5,
                bg0_std=2.5e-4,
            )
        ]
        rad_u32 = self.raddop_meas_base.astype("<f4").view("<u4")
        t_u32 = self.t_arr.astype("<f4").view("<u4")
        for k in range(self.n_steps):
            cmds.append(
                ImuNavCmd(
                    step_id=base + 1 + k,
                    flags=int(fl[k]),
                    dt_s=0.01,
                    w_meas_rads=(float(w_meas[k, 0]), float(w_meas[k, 1]), float(w_meas[k, 2])),
                    f_meas_mps2=(
                        float(self.f_meas_base[k, 0]),
                        float(self.f_meas_base[k, 1]),
                        float(self.f_meas_base[k, 2]),
                    ),
                    gnss_pos_m=(
                        float(self.gnss_meas_base[k, 0]),
                        float(self.gnss_meas_base[k, 1]),
                        float(self.gnss_meas_base[k, 2]),
                    ),
                    alt_baro_m=float(self.radalt_meas_base[k]),
                    reserved_cmd=(0, int(rad_u32[k]) if self.rad_ok[k] else 0, int(t_u32[k])),
                )
            )
        pkts = self.client.prepare_imu_batch_packets(
            cmds, flush_ai=False, last_only=True, sample_each_batch=False, ring_batch_size=27
        )
        mbs = self.client.execute_prepared_imu_batches(pkts, tail_only=True)
        mb = mbs[-1]
        de = float(mb.pos_m[0] - self.pad_enu[0])
        dn = float(mb.pos_m[1] - self.pad_enu[1])
        du = float(mb.pos_m[2] - self.pad_enu[2])
        d_horiz = math.hypot(de, dn)
        d_3d = math.sqrt(d_horiz * d_horiz + du * du)
        att_err = _quat_wxyz_to_rot_err_deg(mb.quat, self.R_td_true)
        return {
            "d_horiz_m": d_horiz,
            "d_3d_m": d_3d,
            "east_err_m": de,
            "north_err_m": dn,
            "up_err_m": du,
            "att_err_deg": att_err,
        }

    def evaluate_detail(self, u: np.ndarray) -> dict[str, Any]:
        u_arr = np.asarray(u, dtype=np.float64)
        key = tuple(np.round(u_arr, 6).tolist())
        if key in self.eval_cache:
            return self.eval_cache[key]
        drv, w_meas, fl, q_wxyz = self._build_perturbed_signals(u_arr)
        if self.client is not None and self.silicon_full_r5f:
            res = self.run_live_r5f(u_arr)
        else:
            res = self._run_c99(w_meas, fl, q_wxyz)
        out = {
            **res,
            "u": [float(v) for v in u_arr],
            "u_norm": float(np.linalg.norm(u_arr)),
            "physical": drv.to_dict(),
        }
        self.eval_cache[key] = out
        return out

    def __call__(self, u: np.ndarray) -> float:
        return float(self.evaluate_detail(u)["d_horiz_m"])


# ============================================================================
# 6. End-to-End Campaign Runner & CLI
# ============================================================================


def run_subset_campaign(
    *,
    mock: bool = True,
    host: str = "192.168.1.10",
    port: int = 5000,
    threshold_m: float = LZ1_PAD_SAFE_RADIUS_M,
    p0: float = 0.1,
    n_per_level: int | None = None,
    max_levels: int = 6,
    seed: int = 42,
    cmc_samples: int = 400,
    is_samples: int = 200,
    fs_hil_hz: float = 125_000.0,
    silicon_full_r5f: bool = False,
    command_str: str | None = None,
) -> dict[str, Any]:
    """Run full Booster RTLS rare-event fault-boundary study with CMC & IS baselines."""
    if n_per_level is None:
        n_per_level = 200 if mock else 250

    client: ZUBoardClient | None = None
    hw_info: dict[str, Any] = {}
    if not mock:
        pause_hootl_cockpits((8990, 8991), paused=True)

    t_all0 = time.perf_counter()
    try:
        if not mock:
            client = ZUBoardClient(host=host, port=port, timeout=1.5, mock=False)
            ver = int(client.reg_read(0xEC))
            st = int(client.reg_read(0xE4))
            tier_nib, ii_min, pl_clk_hz = detect_ftrt_tier(client)
            hw_info = {
                "version_hex": f"0x{ver:08X}",
                "status_hex": f"0x{st:08X}",
                "tier_detected": int(tier_nib),
                "pl_clk_mhz": round(pl_clk_hz / 1e6, 3),
                "ii_min": int(ii_min),
            }

        evaluator = BoosterRTLSMissionEvaluator(
            client=client,
            fs_hil_hz=fs_hil_hz,
            silicon_full_r5f=silicon_full_r5f,
            pad_safe_radius_m=threshold_m,
        )

        # 1. Nominal reference point
        nom_detail = evaluator.evaluate_detail(np.zeros(4, dtype=np.float64))

        # 2. Primary Au & Beck Subset Simulation
        ss_res = run_subset_simulation(
            eval_fn=evaluator,
            dim=4,
            threshold=threshold_m,
            p0=p0,
            n_per_level=n_per_level,
            max_levels=max_levels,
            seed=seed,
        )

        # 3. Extract Top 10 most probable failure points (smallest ||u|| above d_crit)
        top_fail_points: list[dict[str, Any]] = []
        for u_vec in ss_res["failure_points_u"][:10]:
            d = evaluator.evaluate_detail(np.asarray(u_vec, dtype=np.float64))
            top_fail_points.append(
                {
                    "u": [round(float(v), 4) for v in d["u"]],
                    "u_norm": round(float(d["u_norm"]), 4),
                    "physical": d["physical"],
                    "miss_distance_m": round(float(d["d_horiz_m"]), 3),
                    "miss_3d_m": round(float(d["d_3d_m"]), 3),
                    "att_err_deg": round(float(d["att_err_deg"]), 3),
                }
            )

        # 4. Optional live R5F hardware parity verification on top points in --silicon mode
        live_r5f_parity: dict[str, Any] | None = None
        if client is not None and not silicon_full_r5f:
            verify_pts = [np.zeros(4, dtype=np.float64)] + [
                np.asarray(fp["u"], dtype=np.float64) for fp in top_fail_points[:5]
            ]
            diffs_m: list[float] = []
            rows: list[dict[str, Any]] = []
            t_v0 = time.perf_counter()
            for vp in verify_pts:
                c99_d = evaluator.evaluate_detail(vp)
                hw_d = evaluator.run_live_r5f(vp)
                diff = abs(hw_d["d_horiz_m"] - c99_d["d_horiz_m"])
                diffs_m.append(diff)
                rows.append(
                    {
                        "u": [round(float(v), 3) for v in vp],
                        "c99_d_horiz_m": round(float(c99_d["d_horiz_m"]), 3),
                        "r5f_hw_d_horiz_m": round(float(hw_d["d_horiz_m"]), 3),
                        "abs_diff_m": round(float(diff), 4),
                    }
                )
            live_r5f_parity = {
                "n_verified": len(verify_pts),
                "max_abs_diff_m": round(float(max(diffs_m)), 4) if diffs_m else 0.0,
                "wall_s": round(time.perf_counter() - t_v0, 3),
                "points": rows,
            }

        # 5. CMC cross-check at a moderate intermediate threshold (level 1 threshold, ~1e-2..1e-1)
        mid_lvl = ss_res["levels"][1] if len(ss_res["levels"]) >= 2 else ss_res["levels"][0]
        mid_thresh = float(mid_lvl["threshold"])
        ss_mid_pf = float(mid_lvl["cum_pf"])
        cmc_mid = run_crude_monte_carlo(
            eval_fn=evaluator,
            dim=4,
            threshold=mid_thresh,
            n_samples=cmc_samples,
            seed=seed + 1001,
        )
        cmc_target = run_crude_monte_carlo(
            eval_fn=evaluator,
            dim=4,
            threshold=threshold_m,
            n_samples=cmc_samples,
            seed=seed + 2002,
        )
        cmc_crosscheck = {
            "intermediate_threshold_m": round(mid_thresh, 4),
            "ss_pf_at_intermediate": ss_mid_pf,
            "cmc_at_intermediate": cmc_mid,
            "cmc_at_target": cmc_target,
        }

        # 6. Shifted-Gaussian Importance Sampling baseline at target threshold using MPP design point
        design_u = ss_res["design_point_u"]
        if design_u is None:
            design_u = [2.2, 2.2, 2.5, 2.0]
        is_baseline = run_importance_sampling(
            eval_fn=evaluator,
            dim=4,
            threshold=threshold_m,
            design_point_u=design_u,
            n_samples=is_samples,
            seed=seed + 3003,
        )

        # Equivalent CMC samples needed for the same CoV as Subset Simulation
        pf_hat = float(ss_res["pf_estimate"])
        cov_hat = ss_res["cov"]
        if pf_hat > 0.0 and cov_hat is not None and cov_hat > 0.0:
            eq_cmc_evals = int(math.ceil((1.0 - pf_hat) / (pf_hat * cov_hat * cov_hat)))
            speedup_vs_cmc = float(eq_cmc_evals) / float(max(ss_res["n_total_evals"], 1))
        else:
            eq_cmc_evals = None
            speedup_vs_cmc = None

        total_wall_s = time.perf_counter() - t_all0
        total_evals = int(ss_res["n_total_evals"])
        ss_wall_s = max(float(ss_res["wall_s"]), 1e-6)
        total_sim_s = float(total_evals) * evaluator.horizon_s

        receipt: dict[str, Any] = {
            "provenance": "simulated" if mock else "measured",
            "source": "mock_c99_r5f_firmware" if mock else "live_zuboard_1cg_silicon",
            "r5f_execution_mode": (
                "c99_parity"
                if mock
                else ("full_live_r5f" if silicon_full_r5f else "c99_with_live_silicon_residuals_and_r5f_top5_parity")
            ),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": int(seed),
            "command": command_str or " ".join(sys.argv),
            "git_sha": _get_git_sha(),
            "hw": hw_info,
            "silicon_gyro_harvest": evaluator.harvest_meta,
            "live_r5f_parity": live_r5f_parity,
            "dim": 4,
            "fault_driver_names": list(FAULT_DRIVER_NAMES),
            "threshold_m": float(threshold_m),
            "p0": float(p0),
            "n_per_level": int(n_per_level),
            "max_levels": int(max_levels),
            "nominal_eval": {
                "u": [0.0, 0.0, 0.0, 0.0],
                "miss_distance_m": round(float(nom_detail["d_horiz_m"]), 4),
                "miss_3d_m": round(float(nom_detail["d_3d_m"]), 4),
                "att_err_deg": round(float(nom_detail["att_err_deg"]), 4),
                "physical": nom_detail["physical"],
            },
            "levels": ss_res["levels"],
            "pf_estimate": ss_res["pf_estimate"],
            "cov": ss_res["cov"],
            "ci_95": ss_res["ci_95"],
            "n_total_evals": total_evals,
            "reached_target": ss_res["reached_target"],
            "design_point_u": ss_res["design_point_u"],
            "equivalent_cmc_evals": eq_cmc_evals,
            "speedup_vs_cmc_x": round(speedup_vs_cmc, 1) if speedup_vs_cmc is not None else None,
            "cmc_crosscheck": cmc_crosscheck,
            "is_baseline": is_baseline,
            "top_failure_points": top_fail_points,
            "u_samples_by_level": ss_res["u_samples_by_level"],
            "timing": {
                "wall_s": round(total_wall_s, 3),
                "ss_wall_s": round(ss_wall_s, 3),
                "hw_harvest_s": round(evaluator.hw_harvest_s, 3),
                "horizon_s": round(evaluator.horizon_s, 2),
                "total_sim_s": round(total_sim_s, 2),
                "evals_per_s": round(float(total_evals) / ss_wall_s, 2),
                "ftrt_x": round(total_sim_s / ss_wall_s, 1),
            },
        }
        return receipt
    finally:
        if client is not None:
            try:
                restore_postboot_1mhz_axes(client)
            finally:
                client.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Au & Beck (2001) Subset Simulation for Booster RTLS Fault Boundaries")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="Run offline using compiled C99 R5F firmware")
    mode.add_argument("--silicon", action="store_true", help="Use live ZUBoard 1CG 125 kHz silicon residuals + R5F check")
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--threshold-m", type=float, default=LZ1_PAD_SAFE_RADIUS_M)
    ap.add_argument("--p0", type=float, default=0.1)
    ap.add_argument("--n-per-level", type=int, default=None)
    ap.add_argument("--max-levels", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cmc-samples", type=int, default=400)
    ap.add_argument("--is-samples", type=int, default=200)
    ap.add_argument("--fs-hil-hz", type=float, default=125_000.0)
    ap.add_argument("--silicon-full-r5f", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    use_mock = not args.silicon
    receipt = run_subset_campaign(
        mock=use_mock,
        host=args.host,
        port=args.port,
        threshold_m=args.threshold_m,
        p0=args.p0,
        n_per_level=args.n_per_level,
        max_levels=args.max_levels,
        seed=args.seed,
        cmc_samples=args.cmc_samples,
        is_samples=args.is_samples,
        fs_hil_hz=args.fs_hil_hz,
        silicon_full_r5f=args.silicon_full_r5f,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    t_info = receipt["timing"]
    print(
        f"=== Subset Simulation ({receipt['provenance']}) | "
        f"P_f={receipt['pf_estimate']:.3e} (CoV={receipt['cov']}, "
        f"95% CI=[{receipt['ci_95'][0]:.2e}, {receipt['ci_95'][1]:.2e}]) | "
        f"evals={receipt['n_total_evals']} | {t_info['ftrt_x']:.1f}x RT ({t_info['wall_s']:.2f}s wall) ==="
    )
    for lv in receipt["levels"]:
        print(
            f"  L{lv['level']}: thr={lv['threshold']:8.3f} m | p_k={lv['p_k']:.3f} | "
            f"gamma={lv['gamma_k']:.3f} | cov_k={lv['cov_k']:.3f} | cum_pf={lv['cum_pf']:.3e}"
        )
    is_b = receipt["is_baseline"]
    print(
        f"  IS baseline: P_f={is_b['pf_estimate']:.3e} | ESS={is_b['ess']:.1f}/{is_b['n_samples']} | "
        f"eq CMC={receipt['equivalent_cmc_evals']} ({receipt['speedup_vs_cmc_x']}x speedup)"
    )
    print(f"Saved receipt -> {args.out}")


if __name__ == "__main__":
    main()
