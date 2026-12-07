"""Stage 2 Reference Multi-Target Radar Tracker (Kalman / Alpha-Beta + Hungarian GNN + M-of-N)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

# =============================================================================
# Kalman / Alpha-Beta Tracker + GNN Association + M-of-N Track Manager
# =============================================================================
class KalmanRangeDopplerFilter:
    """2-state Constant-Velocity Range-Doppler filter on ``x = [range_m, vel_mps]^T``.

    Supports both full optimal Kalman covariance updates (``mode="kalman"``)
    and fixed-gain ``alpha-beta`` updates (``mode="alpha_beta"``) while
    exposing innovation covariance ``S`` for Mahalanobis GNN gating.
    """

    def __init__(
        self,
        init_range_m: float,
        init_vel_mps: float,
        sigma_r_m: float = 8.0,
        sigma_v_mps: float = 2.0,
        sigma_a_mps2: float = 4.0,
        mode: str = "kalman",
        alpha: float = 0.55,
        beta: float = 0.35,
    ) -> None:
        self.x = np.array([float(init_range_m), float(init_vel_mps)], dtype=np.float64)
        self.P = np.diag([sigma_r_m ** 2 * 2.0, sigma_v_mps ** 2 * 2.0]).astype(np.float64)
        self.R = np.diag([sigma_r_m ** 2, sigma_v_mps ** 2]).astype(np.float64)
        self.sigma_a = float(sigma_a_mps2)
        self.mode = mode
        self.alpha = float(alpha)
        self.beta = float(beta)

    def predict(self, dt_s: float) -> np.ndarray:
        F = np.array([[1.0, dt_s], [0.0, 1.0]], dtype=np.float64)
        q = self.sigma_a ** 2
        Q = q * np.array(
            [[0.25 * dt_s ** 4, 0.5 * dt_s ** 3], [0.5 * dt_s ** 3, dt_s ** 2]],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x.copy()

    def innovation_cov(self) -> np.ndarray:
        return self.P + self.R

    def mahalanobis_sq(self, z: np.ndarray) -> float:
        y = np.asarray(z, dtype=np.float64) - self.x
        S = self.innovation_cov()
        return float(y.T @ np.linalg.solve(S, y))

    def update(self, z: np.ndarray) -> np.ndarray:
        z_arr = np.asarray(z, dtype=np.float64)
        y = z_arr - self.x
        S = self.innovation_cov()
        if self.mode == "alpha_beta":
            K = np.diag([self.alpha, self.beta])
            self.x = self.x + K @ y
            I_KH = np.eye(2) - K
            self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        else:
            K = np.linalg.solve(S.T, self.P.T).T
            self.x = self.x + K @ y
            I_KH = np.eye(2) - K
            # Joseph stabilized covariance update
            self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x.copy()


@dataclass
class Track:
    """Single radar target track managed by M-of-N lifecycle logic."""

    track_id: int
    kf: KalmanRangeDopplerFilter
    status: str = "TENTATIVE"  # TENTATIVE | CONFIRMED | COASTING | DELETED
    age: int = 1
    hits: int = 1
    consecutive_misses: int = 0
    recent_hits: list[int] = field(default_factory=lambda: [1])
    history: list[tuple[int, float, float]] = field(default_factory=list)


def gnn_associate(
    tracks: list[Track],
    measurements: list[np.ndarray],
    gate_chi2: float = 16.0,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Global Nearest Neighbor (GNN) association via Hungarian algorithm on Mahalanobis^2."""
    n_t = len(tracks)
    n_m = len(measurements)
    if n_t == 0 or n_m == 0:
        return [], list(range(n_t)), list(range(n_m))

    huge = 1e6
    cost = np.full((n_t, n_m), huge, dtype=np.float64)
    for ti, trk in enumerate(tracks):
        for mi, z in enumerate(measurements):
            d2 = trk.kf.mahalanobis_sq(z)
            if d2 <= gate_chi2:
                cost[ti, mi] = d2

    row_ind, col_ind = linear_sum_assignment(cost)
    matched: list[tuple[int, int]] = []
    matched_t: set[int] = set()
    matched_m: set[int] = set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if cost[r, c] <= gate_chi2:
            matched.append((r, c))
            matched_t.add(r)
            matched_m.add(c)

    unmatched_t = [i for i in range(n_t) if i not in matched_t]
    unmatched_m = [j for j in range(n_m) if j not in matched_m]
    return matched, unmatched_t, unmatched_m


class TrackManager:
    """Multi-target radar track manager (GNN + M-of-N confirm + coast/delete)."""

    def __init__(
        self,
        m_confirm: int = 3,
        n_confirm: int = 4,
        max_coast: int = 4,
        gate_chi2: float = 16.0,
        sigma_r_m: float = 8.0,
        sigma_v_mps: float = 2.0,
        sigma_a_mps2: float = 4.0,
        filter_mode: str = "kalman",
    ) -> None:
        self.m_confirm = m_confirm
        self.n_confirm = n_confirm
        self.max_coast = max_coast
        self.gate_chi2 = gate_chi2
        self.sigma_r_m = sigma_r_m
        self.sigma_v_mps = sigma_v_mps
        self.sigma_a_mps2 = sigma_a_mps2
        self.filter_mode = filter_mode
        self.tracks: list[Track] = []
        self.deleted_tracks: list[Track] = []
        self._next_id = 1
        self.frame_idx = 0

    def step(
        self,
        detections_phys: list[dict[str, float]],
        dt_s: float,
    ) -> list[Track]:
        """Predict active tracks, GNN-associate measurements, and apply M-of-N lifecycle."""
        for trk in self.tracks:
            trk.kf.predict(dt_s)
            trk.age += 1

        meas = [np.array([d["range_m"], d["vel_mps"]], dtype=np.float64) for d in detections_phys]
        matched, unmatched_t, unmatched_m = gnn_associate(
            self.tracks, meas, gate_chi2=self.gate_chi2
        )

        for ti, mi in matched:
            trk = self.tracks[ti]
            trk.kf.update(meas[mi])
            trk.hits += 1
            trk.consecutive_misses = 0
            trk.recent_hits.append(1)
            if len(trk.recent_hits) > self.n_confirm:
                trk.recent_hits.pop(0)
            if trk.status in ("TENTATIVE", "COASTING"):
                if trk.status == "COASTING" or sum(trk.recent_hits) >= self.m_confirm:
                    trk.status = "CONFIRMED"
            trk.history.append((self.frame_idx, float(trk.kf.x[0]), float(trk.kf.x[1])))

        survivors: list[Track] = []
        for ti, trk in enumerate(self.tracks):
            if ti in unmatched_t:
                trk.consecutive_misses += 1
                trk.recent_hits.append(0)
                if len(trk.recent_hits) > self.n_confirm:
                    trk.recent_hits.pop(0)
                if trk.status == "CONFIRMED":
                    trk.status = "COASTING"
                if (
                    (trk.status == "TENTATIVE" and trk.consecutive_misses >= 2)
                    or (trk.consecutive_misses > self.max_coast)
                ):
                    trk.status = "DELETED"
                    self.deleted_tracks.append(trk)
                    continue
                trk.history.append((self.frame_idx, float(trk.kf.x[0]), float(trk.kf.x[1])))
            survivors.append(trk)
        self.tracks = survivors

        # Spawn tentative tracks for unmatched measurements
        for mi in unmatched_m:
            z = meas[mi]
            kf = KalmanRangeDopplerFilter(
                init_range_m=float(z[0]),
                init_vel_mps=float(z[1]),
                sigma_r_m=self.sigma_r_m,
                sigma_v_mps=self.sigma_v_mps,
                sigma_a_mps2=self.sigma_a_mps2,
                mode=self.filter_mode,
            )
            trk = Track(
                track_id=self._next_id,
                kf=kf,
                status="CONFIRMED" if self.m_confirm <= 1 else "TENTATIVE",
                history=[(self.frame_idx, float(z[0]), float(z[1]))],
            )
            self._next_id += 1
            self.tracks.append(trk)

        self.frame_idx += 1
        return [t for t in self.tracks if t.status in ("CONFIRMED", "COASTING")]


def evaluate_track_custody(
    truth_trajectories: list[list[tuple[float, float]]],
    confirmed_frames: list[list[tuple[int, float, float]]],
    range_tol_m: float = 40.0,
    vel_tol_mps: float = 8.0,
    warmup_frames: int = 3,
) -> dict[str, float]:
    """Evaluate multi-target track custody (continuity, ID swaps, RMSE) after warmup.

    Args:
        truth_trajectories: Per-target list over frames of ``(true_range_m, true_vel_mps)``.
        confirmed_frames: Per-frame list of ``(track_id, est_range_m, est_vel_mps)``.
    """
    n_targets = len(truth_trajectories)
    n_frames = len(confirmed_frames)
    total_eval = 0
    covered_eval = 0
    id_swaps = 0
    dominant_ids: list[int | None] = [None] * n_targets
    r_errs: list[float] = []
    v_errs: list[float] = []

    for f in range(warmup_frames, n_frames):
        ests = confirmed_frames[f]
        for ti in range(n_targets):
            total_eval += 1
            tr_r, tr_v = truth_trajectories[ti][f]
            best = None
            best_score = float("inf")
            for tid, er, ev in ests:
                dr = abs(er - tr_r)
                dv = abs(ev - tr_v)
                if dr <= range_tol_m and dv <= vel_tol_mps:
                    score = (dr / range_tol_m) ** 2 + (dv / vel_tol_mps) ** 2
                    if score < best_score:
                        best_score = score
                        best = (tid, er, ev)
            if best is not None:
                tid, er, ev = best
                covered_eval += 1
                r_errs.append(er - tr_r)
                v_errs.append(ev - tr_v)
                if dominant_ids[ti] is None:
                    dominant_ids[ti] = tid
                elif dominant_ids[ti] != tid:
                    id_swaps += 1
                    dominant_ids[ti] = tid

    custody = covered_eval / float(max(total_eval, 1))
    r_rmse = float(np.sqrt(np.mean(np.square(r_errs)))) if r_errs else float("inf")
    v_rmse = float(np.sqrt(np.mean(np.square(v_errs)))) if v_errs else float("inf")
    return {
        "custody_ratio": custody,
        "id_swaps": float(id_swaps),
        "range_rmse_m": r_rmse,
        "vel_rmse_mps": v_rmse,
    }
