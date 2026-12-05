"""Multi-PRF Staggered Cycling & M-of-N Range/Doppler Disambiguation.

Implements real pulse-Doppler PRF scheduling (e.g., 3-of-5 MPRF, 3-of-8 Tactical
MPRF, 2-of-4 Fast HPRF) and motion-compensated 2D M-of-N coincidence clustering
purely on live CFAR detections — resolving true slant range out to 200+ km and
true radial velocity past +/-350 m/s while surviving TX range eclipsing and DC
zoner blind speeds.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

C_MPS = 299_792_458.0


PRF_SCHEDULES: dict[str, dict[str, Any]] = {
    "off": {
        "label": "OFF — Fixed Single PRF",
        "prfs_khz": [],
        "default_m": 1,
        "description": "Single constant PRF selected by the Pulse Rate dropdown.",
    },
    "mprf_3of5": {
        "label": "3-of-5 Staggered MPRF (13.7–24.1 kHz)",
        "prfs_khz": [13.7, 15.9, 18.3, 21.1, 24.1],
        "default_m": 3,
        "description": "5-PRF coprime MPRF cycle (R_ua 6.2–10.9 km, 14–24% duty); resolves 200+ km & wrapped Doppler while tolerating up to 2 eclipsed dwells.",
    },
    "mprf_3of8": {
        "label": "3-of-8 Tactical MPRF (11.3–21.1 kHz)",
        "prfs_khz": [11.3, 12.7, 14.1, 15.7, 17.3, 18.7, 19.9, 21.1],
        "default_m": 3,
        "description": "Classic 8-PRF airborne/ground tactical prime-spaced cycle; maximum eclipsing immunity and ghost rejection out to 200+ km.",
    },
    "hprf_2of4": {
        "label": "2-of-4 Fast Staggered PRF (17.3–29.3 kHz)",
        "prfs_khz": [17.3, 20.9, 25.1, 29.3],
        "default_m": 2,
        "description": "4-PRF prime-spaced fast-revisit cycle (v_ua ±79–133 m/s) with rapid 4-CPI disambiguation.",
    },
}


@dataclass
class DwellSnapshot:
    """CFAR detection snapshot for one CPI dwell at a specific PRF."""

    seq: int
    t_s: float
    prf_khz: float
    r_ua_m: float
    v_ua_mps: float
    range_bin_m: float
    dv_mps: float
    # Arrays of shape (K,) for the detections in this dwell (capped to strongest K)
    det_r_m: np.ndarray
    det_v_mps: np.ndarray
    det_pow: np.ndarray


class MultiPRFDisambiguator:
    """Sliding N-dwell M-of-N Range/Doppler ambiguity resolver (no truth knowledge)."""

    def __init__(
        self,
        schedule_key: str = "mprf_3of5",
        m_required: int | None = None,
        r_max_m: float = 210_000.0,
        v_max_mps: float = 340.0,
        max_dets_per_dwell: int = 24,
    ) -> None:
        self.schedule_key = schedule_key if schedule_key in PRF_SCHEDULES else "mprf_3of5"
        sched = PRF_SCHEDULES[self.schedule_key]
        self.prfs_khz: list[float] = list(sched["prfs_khz"])
        self.n_prfs: int = max(len(self.prfs_khz), 1)
        default_m = int(sched["default_m"])
        self.m_required: int = max(2, min(self.n_prfs, int(m_required if m_required is not None else default_m)))
        self.r_max_m = float(r_max_m)
        self.v_max_mps = float(v_max_mps)
        self.max_dets_per_dwell = int(max_dets_per_dwell)
        self.cycle_idx: int = 0
        self.dwells: deque[DwellSnapshot] = deque(maxlen=self.n_prfs)

    def configure(self, schedule_key: str, m_required: int | None = None) -> None:
        key = schedule_key if schedule_key in PRF_SCHEDULES else "off"
        sched = PRF_SCHEDULES[key]
        prfs = list(sched["prfs_khz"])
        n_new = max(len(prfs), 1)
        m_def = int(sched["default_m"])
        m_new = max(2, min(n_new, int(m_required if m_required is not None else m_def))) if len(prfs) >= 2 else 1
        if key != self.schedule_key or prfs != self.prfs_khz:
            self.schedule_key = key
            self.prfs_khz = prfs
            self.n_prfs = n_new
            self.cycle_idx = 0
            self.dwells = deque(maxlen=self.n_prfs)
        self.m_required = m_new

    def reset(self) -> None:
        self.cycle_idx = 0
        self.dwells.clear()

    def next_prf_khz(self) -> tuple[float, int]:
        """Return `(prf_khz, slot_idx)` for the next CPI dwell and advance the schedule."""
        if not self.prfs_khz:
            return 30.0, 0
        slot = self.cycle_idx % len(self.prfs_khz)
        self.cycle_idx += 1
        return float(self.prfs_khz[slot]), slot

    def push_dwell(
        self,
        seq: int,
        t_s: float,
        prf_khz: float,
        r_ua_m: float,
        v_ua_mps: float,
        range_bin_m: float,
        dv_mps: float,
        det_r_m: list[float] | np.ndarray,
        det_v_mps: list[float] | np.ndarray,
        det_pow: list[float] | np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Append one dwell's CFAR detections and return current M-of-N disambiguated targets."""
        r_arr = np.asarray(det_r_m, dtype=np.float64)
        v_arr = np.asarray(det_v_mps, dtype=np.float64)
        p_arr = np.ones_like(r_arr) if det_pow is None else np.asarray(det_pow, dtype=np.float64)

        if r_arr.size > self.max_dets_per_dwell:
            top_idx = np.argsort(p_arr)[::-1][: self.max_dets_per_dwell]
            r_arr = r_arr[top_idx]
            v_arr = v_arr[top_idx]
            p_arr = p_arr[top_idx]

        snap = DwellSnapshot(
            seq=int(seq),
            t_s=float(t_s),
            prf_khz=float(prf_khz),
            r_ua_m=float(r_ua_m),
            v_ua_mps=float(v_ua_mps),
            range_bin_m=float(range_bin_m),
            dv_mps=float(dv_mps),
            det_r_m=r_arr,
            det_v_mps=v_arr,
            det_pow=p_arr,
        )
        self.dwells.append(snap)
        return self.resolve()

    def resolve(self) -> list[dict[str, Any]]:
        """Run motion-compensated 2D M-of-N Range/Doppler coincidence across the dwell ring."""
        n_have = len(self.dwells)
        if n_have < self.m_required or len(self.prfs_khz) < 2:
            return []

        dwell_list = list(self.dwells)
        t_now = dwell_list[-1].t_s

        # By the pigeonhole principle, any target present in >= M of N dwells MUST appear
        # in at least one of the newest (n_have - M + 1) dwells.
        n_seed_dwells = max(1, n_have - self.m_required + 1)
        seed_indices = list(range(n_have - n_seed_dwells, n_have))

        # Precompute per-dwell tolerances & time offsets relative to t_now
        dt_arr = [d.t_s - t_now for d in dwell_list]
        tol_r_arr = [max(95.0, 2.4 * d.range_bin_m) for d in dwell_list]
        tol_v_arr = [max(9.0, 1.8 * d.dv_mps) for d in dwell_list]

        # Build candidate (R_now_m, v_cand_mps) hypotheses from seed dwells
        cand_r_list: list[np.ndarray] = []
        cand_v_list: list[np.ndarray] = []
        for s_idx in seed_indices:
            sd = dwell_list[s_idx]
            if sd.det_r_m.size == 0:
                continue
            dt_s = dt_arr[s_idx]
            two_v_ua = 2.0 * sd.v_ua_mps
            max_kv = int(math.ceil((self.v_max_mps + sd.v_ua_mps) / max(two_v_ua, 1.0)))
            max_kr = int(math.ceil(self.r_max_m / max(sd.r_ua_m, 100.0)))
            kr_grid = np.arange(0, max_kr + 1, dtype=np.float64)

            for r0, v0 in zip(sd.det_r_m.tolist(), sd.det_v_mps.tolist()):
                v_cands = []
                for kv in range(-max_kv, max_kv + 1):
                    vc = v0 + kv * two_v_ua
                    if abs(vc) <= self.v_max_mps:
                        v_cands.append(vc)
                if not v_cands:
                    continue
                for vc in v_cands:
                    # Compensate seed range to t_now: R_now = (r0 + k_r * R_ua) - v * (t_seed - t_now)
                    r_now_vec = (r0 + kr_grid * sd.r_ua_m) - vc * dt_s
                    valid = (r_now_vec >= 500.0) & (r_now_vec <= self.r_max_m)
                    if np.any(valid):
                        rv = r_now_vec[valid]
                        cand_r_list.append(rv)
                        cand_v_list.append(np.full(rv.shape, vc, dtype=np.float64))

        if not cand_r_list:
            return []

        cand_r = np.concatenate(cand_r_list)
        cand_v = np.concatenate(cand_v_list)

        # Fine deduplication on (80 m, 4 m/s) bins to keep scoring fast without losing true hypotheses
        key_r = np.round(cand_r / 80.0).astype(np.int64)
        key_v = np.round(cand_v / 4.0).astype(np.int64)
        keys = key_r * 100_000 + key_v
        _, uniq_idx = np.unique(keys, return_index=True)
        cand_r = cand_r[uniq_idx]
        cand_v = cand_v[uniq_idx]
        n_cands = cand_r.size

        # Vectorized voting across all n_have dwells!
        votes = np.zeros(n_cands, dtype=np.int32)
        vote_mask = np.zeros((n_cands, n_have), dtype=bool)
        matched_det_idx = np.full((n_cands, n_have), -1, dtype=np.int32)

        for j, dj in enumerate(dwell_list):
            if dj.det_r_m.size == 0:
                continue
            r_ua = dj.r_ua_m
            v_ua = dj.v_ua_mps
            two_v_ua = 2.0 * v_ua
            tol_r = tol_r_arr[j]
            tol_v = tol_v_arr[j]

            # Predicted folded (r, v) at dwell j for every candidate (shape: n_cands)
            r_at_j = cand_r + cand_v * dt_arr[j]
            r_pred = np.mod(r_at_j, r_ua)
            v_pred = np.mod(cand_v + v_ua, two_v_ua) - v_ua

            # Pairwise circular residuals against dwell j detections: (n_cands, K_j)
            dr_raw = np.abs(r_pred[:, None] - dj.det_r_m[None, :])
            dr = np.minimum(dr_raw, r_ua - dr_raw)
            dv_raw = np.abs(v_pred[:, None] - dj.det_v_mps[None, :])
            dv = np.minimum(dv_raw, two_v_ua - dv_raw)

            ok = (dr <= tol_r) & (dv <= tol_v)
            cost = np.where(ok, (dr / tol_r) ** 2 + (dv / tol_v) ** 2, 1e9)
            best_d = np.argmin(cost, axis=1)
            best_cost = cost[np.arange(n_cands), best_d]
            hit = best_cost < 1e8

            if np.any(hit):
                votes[hit] += 1
                vote_mask[hit, j] = True
                matched_det_idx[hit, j] = best_d[hit]

        win_idx = np.where(votes >= self.m_required)[0]
        if win_idx.size == 0:
            return []

        # Refine (R_now, v_cand) from voting dwells & prepare for greedy exclusive detection assignment
        scored: list[dict[str, Any]] = []
        for idx in win_idx.tolist():
            m_votes = int(votes[idx])
            r_hyp = float(cand_r[idx])
            v_hyp = float(cand_v[idx])

            r_unfolded_samples = []
            v_unfolded_samples = []
            voting_prfs = []
            used_pairs: list[tuple[int, int]] = []
            total_pow = 0.0
            for j in range(n_have):
                if not vote_mask[idx, j]:
                    continue
                dj = dwell_list[j]
                di = int(matched_det_idx[idx, j])
                r_meas = float(dj.det_r_m[di])
                v_meas = float(dj.det_v_mps[di])
                total_pow += float(dj.det_pow[di])
                voting_prfs.append(round(dj.prf_khz, 2))
                used_pairs.append((j, di))

                two_v_ua = 2.0 * dj.v_ua_mps
                kv_best = round((v_hyp - v_meas) / max(two_v_ua, 1.0))
                v_unfold = v_meas + kv_best * two_v_ua
                v_unfolded_samples.append(v_unfold)

                r_expected_j = r_hyp + v_hyp * dt_arr[j]
                kr_best = round((r_expected_j - r_meas) / max(dj.r_ua_m, 100.0))
                r_unfold_now = (r_meas + kr_best * dj.r_ua_m) - v_unfold * dt_arr[j]
                r_unfolded_samples.append(r_unfold_now)

            r_ref = float(np.mean(r_unfolded_samples))
            v_ref = float(np.mean(v_unfolded_samples))
            rms_r = float(np.sqrt(np.mean((np.asarray(r_unfolded_samples) - r_ref) ** 2)))
            rms_v = float(np.sqrt(np.mean((np.asarray(v_unfolded_samples) - v_ref) ** 2)))
            # Reject loose coincidental ghosts whose RMS spread exceeds physical measurement noise
            if rms_r > 75.0 or rms_v > 6.5:
                continue

            scored.append({
                "votes": m_votes,
                "n_window": n_have,
                "n_schedule": len(self.prfs_khz),
                "range_m": r_ref,
                "range_km": round(r_ref / 1000.0, 3),
                "vel_mps": round(v_ref, 2),
                "rms_r_m": round(rms_r, 1),
                "rms_v_mps": round(rms_v, 2),
                "voting_prfs_khz": voting_prfs,
                "total_pow": total_pow,
                "latest_voted": bool(vote_mask[idx, n_have - 1]),
                "_pairs": used_pairs,
                "_score": (m_votes, -round(rms_r / 8.0, 2), -round(rms_v, 2), total_pow),
            })

        # Greedy exclusive detection assignment (eliminates secondary CRT ghosts sharing the same hits!)
        scored.sort(key=lambda x: x["_score"], reverse=True)
        claimed: set[tuple[int, int]] = set()
        resolved: list[dict[str, Any]] = []
        for item in scored:
            free_pairs = [p for p in item["_pairs"] if p not in claimed]
            if len(free_pairs) < self.m_required:
                continue
            dup = False
            for kept in resolved:
                if abs(item["range_m"] - kept["range_m"]) < 450.0 and abs(item["vel_mps"] - kept["vel_mps"]) < 20.0:
                    dup = True
                    break
            if dup:
                continue
            for p in item["_pairs"]:
                claimed.add(p)
            out_item = {k: v for k, v in item.items() if not k.startswith("_")}
            out_item["id"] = len(resolved) + 1
            resolved.append(out_item)
            if len(resolved) >= 8:
                break
        return resolved
