"""Pure-NumPy strictly-causal trained AI-IMU 1D-CNN covariance adapter.

Loads the BN-folded weights exported from `model/ai_imu_causal_r5f.pt`
(`host/hootl/ai_imu_causal_weights.npz`, 83,429 parameters, 152.9 KB compressed)
and runs an exact streaming circular-ring mirror of `CausalAIIMUAdapterNet`
(matching bare-metal Cortex-R5F `sw/r5f_realtime/src/ai_imu_cnn.c`) with zero
PyTorch runtime dependency (~28 us/step at stride-5, ~47 us/step every step).
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np

WEIGHTS_PATH = Path(__file__).resolve().parent / "ai_imu_causal_weights.npz"

MODEL_SPEC: dict[str, Any] = {
    "name": "CausalAIIMUAdapterNet",
    "checkpoint": "model/ai_imu_causal_r5f.pt",
    "weights_file": "host/hootl/ai_imu_causal_weights.npz",
    "n_params": 83_429,
    "in_ch": 8,
    "hidden": 48,
    "receptive_field_steps": 80,
    "architecture": "4-layer dilated causal Conv1d (d=1,2,4,2) + Avg64/Max64/Rec8 pool + 288->96->5 MLP",
}

_TAP_OFFS_C1 = np.array([4, 3, 2, 1, 0], dtype=np.int64)
_TAP_OFFS_C2 = np.array([8, 6, 4, 2, 0], dtype=np.int64)
_TAP_OFFS_C3 = np.array([8, 4, 0], dtype=np.int64)
_TAP_OFFS_C4 = np.array([4, 2, 0], dtype=np.int64)
_REC8_OFFS = np.arange(8, dtype=np.int64)


def _silu_f32(x: np.ndarray) -> np.ndarray:
    """Fast numerically-safe SiLU activation in float32."""
    xc = np.clip(x, -30.0, 30.0)
    return x / (1.0 + np.exp(-xc))


@lru_cache(maxsize=2)
def _load_folded_weights(path_str: str) -> dict[str, np.ndarray]:
    """Load BN-folded weights once per process into contiguous float32 BLAS arrays."""
    with np.load(path_str) as d:
        w = {
            "c1_w": np.ascontiguousarray(d["c1_w"].astype(np.float32).reshape(48, 5 * 8)),
            "c1_b": np.ascontiguousarray(d["c1_b"].astype(np.float32)),
            "c2_w": np.ascontiguousarray(d["c2_w"].astype(np.float32).reshape(48, 5 * 48)),
            "c2_b": np.ascontiguousarray(d["c2_b"].astype(np.float32)),
            "c3_w": np.ascontiguousarray(d["c3_w"].astype(np.float32).reshape(96, 3 * 48)),
            "c3_b": np.ascontiguousarray(d["c3_b"].astype(np.float32)),
            "c4_w": np.ascontiguousarray(d["c4_w"].astype(np.float32).reshape(96, 3 * 96)),
            "c4_b": np.ascontiguousarray(d["c4_b"].astype(np.float32)),
            "h1_w": np.ascontiguousarray(d["h1_w"].astype(np.float32)),
            "h1_b": np.ascontiguousarray(d["h1_b"].astype(np.float32)),
            "h2_w": np.ascontiguousarray(d["h2_w"].astype(np.float32)),
            "h2_b": np.ascontiguousarray(d["h2_b"].astype(np.float32)),
        }
    for arr in w.values():
        arr.setflags(write=False)
    return w


class TrainedAIIMUCovarianceAdapter:
    """Streaming strictly-causal 1D-CNN predicting (q_acc, q_gyr, r_nhc, r_grav, p_zupt)."""

    def __init__(
        self,
        weights_path: Path | str | None = None,
        head_stride: int = 1,
    ) -> None:
        p = Path(weights_path) if weights_path is not None else WEIGHTS_PATH
        if not p.is_file():
            raise FileNotFoundError(
                f"Trained AI-IMU weights not found at {p}. "
                "Generate via: python model/export_ai_imu_r5f.py --npz-only"
            )
        self.weights_path = p
        self._w = _load_folded_weights(str(p.resolve()))
        self.head_stride = max(1, int(head_stride))
        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self.r0 = np.zeros((8, 8), dtype=np.float32)
        self.p0 = 0
        self.r1 = np.zeros((16, 48), dtype=np.float32)
        self.p1 = 0
        self.r2 = np.zeros((16, 48), dtype=np.float32)
        self.p2 = 0
        self.r3 = np.zeros((8, 96), dtype=np.float32)
        self.p3 = 0
        self.r4 = np.zeros((64, 96), dtype=np.float32)
        self.p4 = 0
        self.last_raw = np.array([0.0, 0.0, 0.0, 0.0, -6.0], dtype=np.float32)
        self._prev_f: np.ndarray | None = None
        self._prev_w: np.ndarray | None = None
        self.last_out: dict[str, float] = {
            "q_acc_mult": 1.0,
            "q_gyr_mult": 1.0,
            "r_nhc_mult": 1.0,
            "r_grav_mult": 1.0,
            "p_zupt": 0.0,
        }

    @staticmethod
    def pack_features(
        f_meas_mps2: np.ndarray,
        w_meas_rads: np.ndarray,
        g_ref: float = 9.80665,
    ) -> np.ndarray:
        """Pack 8-channel normalized IMU feature vector matching `ai_imu_cnn_pack_features_q10()`."""
        fx, fy, fz = float(f_meas_mps2[0]), float(f_meas_mps2[1]), float(f_meas_mps2[2])
        wx, wy, wz = float(w_meas_rads[0]), float(w_meas_rads[1]), float(w_meas_rads[2])
        a_norm = math.sqrt(fx * fx + fy * fy + fz * fz)
        w_norm = math.sqrt(wx * wx + wy * wy + wz * wz)
        return np.array(
            [
                fx * 0.1,
                fy * 0.1,
                (fz - g_ref) * 0.1,
                wx,
                wy,
                wz,
                (a_norm - g_ref) * 0.1,
                w_norm,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def decode_outputs(y: np.ndarray) -> dict[str, float]:
        """Decode raw 5-channel CNN logits into bounded covariance multipliers and p_zupt."""
        y0 = float(np.clip(y[0], 0.0, 3.9))
        y1 = float(np.clip(y[1], 0.0, 3.9))
        y2 = float(np.clip(y[2], 0.0, 4.1))
        y3 = float(np.clip(y[3], 0.0, 4.3))
        y4 = float(np.clip(y[4], -12.0, 12.0))
        return {
            "q_acc_mult": math.exp(y0),
            "q_gyr_mult": math.exp(y1),
            "r_nhc_mult": math.exp(y2),
            "r_grav_mult": math.exp(y3),
            "p_zupt": 1.0 / (1.0 + math.exp(-y4)),
        }

    def step_features(self, x_in: np.ndarray, run_head: bool | None = None) -> dict[str, float]:
        """Advance all 4 causal dilated Conv1d ring buffers by one step and decode outputs."""
        w = self._w
        first = self.step_count == 0
        if first:
            self.r0[:] = x_in
            self.p0 = 0
        else:
            self.p0 = (self.p0 + 1) & 7
            self.r0[self.p0] = x_in

        h1 = _silu_f32(w["c1_w"] @ self.r0[(self.p0 - _TAP_OFFS_C1) & 7].ravel() + w["c1_b"])
        if first:
            self.r1[:] = h1
            self.p1 = 0
        else:
            self.p1 = (self.p1 + 1) & 15
            self.r1[self.p1] = h1

        h2 = _silu_f32(w["c2_w"] @ self.r1[(self.p1 - _TAP_OFFS_C2) & 15].ravel() + w["c2_b"])
        if first:
            self.r2[:] = h2
            self.p2 = 0
        else:
            self.p2 = (self.p2 + 1) & 15
            self.r2[self.p2] = h2

        h3 = _silu_f32(w["c3_w"] @ self.r2[(self.p2 - _TAP_OFFS_C3) & 15].ravel() + w["c3_b"])
        if first:
            self.r3[:] = h3
            self.p3 = 0
        else:
            self.p3 = (self.p3 + 1) & 7
            self.r3[self.p3] = h3

        h4 = _silu_f32(w["c4_w"] @ self.r3[(self.p3 - _TAP_OFFS_C4) & 7].ravel() + w["c4_b"])
        if first:
            self.r4[:] = h4
            self.p4 = 0
        else:
            self.p4 = (self.p4 + 1) & 63
            self.r4[self.p4] = h4

        do_head = (first or (self.step_count % self.head_stride == 0)) if run_head is None else bool(run_head)
        self.step_count += 1
        if do_head:
            idx_rec = (self.p4 - _REC8_OFFS) & 63
            feat = np.concatenate(
                [
                    self.r4.mean(axis=0),
                    self.r4.max(axis=0),
                    self.r4[idx_rec].mean(axis=0),
                ]
            )
            hid = _silu_f32(w["h1_w"] @ feat + w["h1_b"])
            self.last_raw = w["h2_w"] @ hid + w["h2_b"]
            self.last_out = self.decode_outputs(self.last_raw)
        return dict(self.last_out)

    def step(
        self,
        f_meas_mps2: np.ndarray,
        w_meas_rads: np.ndarray,
        g_ref: float = 9.80665,
        run_head: bool | None = None,
    ) -> dict[str, float]:
        """Pack raw IMU specific-force and angular-rate readings and run one causal CNN step."""
        x_in = self.pack_features(f_meas_mps2, w_meas_rads, g_ref=g_ref)
        return self.step_features(x_in, run_head=run_head)

    def step_dt(
        self,
        f_meas_mps2: np.ndarray,
        w_meas_rads: np.ndarray,
        dt: float,
        g_ref: float = 9.80665,
    ) -> dict[str, float]:
        """Run rate-matched causal CNN inference (interpolates <=5 sub-steps toward 100 Hz training rate)."""
        f_cur = np.asarray(f_meas_mps2, dtype=np.float64)
        w_cur = np.asarray(w_meas_rads, dtype=np.float64)
        n_sub = max(1, min(5, int(round(float(dt) / 0.01))))
        if n_sub == 1 or self._prev_f is None or self._prev_w is None:
            self._prev_f = f_cur.copy()
            self._prev_w = w_cur.copy()
            return self.step(f_cur, w_cur, g_ref=g_ref)
        f0 = self._prev_f
        w0 = self._prev_w
        out = self.last_out
        for s in range(1, n_sub + 1):
            a = s / float(n_sub)
            out = self.step(
                (1.0 - a) * f0 + a * f_cur,
                (1.0 - a) * w0 + a * w_cur,
                g_ref=g_ref,
                run_head=(s == n_sub),
            )
        self._prev_f = f_cur.copy()
        self._prev_w = w_cur.copy()
        return out

    def snapshot_state(self) -> dict[str, Any]:
        """Capture lightweight deep copy of causal ring buffers for mission rewind."""
        return {
            "step_count": self.step_count,
            "p0": self.p0,
            "p1": self.p1,
            "p2": self.p2,
            "p3": self.p3,
            "p4": self.p4,
            "r0": self.r0.copy(),
            "r1": self.r1.copy(),
            "r2": self.r2.copy(),
            "r3": self.r3.copy(),
            "r4": self.r4.copy(),
            "last_raw": self.last_raw.copy(),
            "prev_f": self._prev_f.copy() if self._prev_f is not None else None,
            "prev_w": self._prev_w.copy() if self._prev_w is not None else None,
            "last_out": dict(self.last_out),
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        """Restore causal ring buffers from a previous rewind snapshot."""
        self.step_count = int(snap["step_count"])
        self.p0 = int(snap["p0"])
        self.p1 = int(snap["p1"])
        self.p2 = int(snap["p2"])
        self.p3 = int(snap["p3"])
        self.p4 = int(snap["p4"])
        self.r0[:] = snap["r0"]
        self.r1[:] = snap["r1"]
        self.r2[:] = snap["r2"]
        self.r3[:] = snap["r3"]
        self.r4[:] = snap["r4"]
        self.last_raw[:] = snap["last_raw"]
        self._prev_f = snap["prev_f"].copy() if snap.get("prev_f") is not None else None
        self._prev_w = snap["prev_w"].copy() if snap.get("prev_w") is not None else None
        self.last_out = dict(snap["last_out"])
