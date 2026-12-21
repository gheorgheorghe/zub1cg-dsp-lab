#!/usr/bin/env python3
"""T4: Direct HIL Neural FDI Training — Zero Sim-to-Silicon Gap.

Trains and benchmarks a strictly causal INT8 dilated Temporal Convolutional Network
(TCN) for gyro Fault Detection and Identification (FDI) directly on live AMD ZUBoard
1CG (XCZU1CG) 125 kHz DMA residual streams (~154x real time).

Architecture (strictly causal, 1,020 MACs/step, 1,057 params, RF=43 steps):
  - Input  (C_IN=4, Q7.8 signed int16):
      [gx_res_dps / 0.5, gy_res_dps / 0.5, gz_res_dps / 0.5, dT_degC / 16.0]
  - Layer 1: Causal Conv1d( 4 -> 12, k=3, d=1 ) + ReLU
  - Layer 2: Causal Conv1d(12 -> 12, k=3, d=4 ) + ReLU
  - Layer 3: Causal Conv1d(12 -> 12, k=3, d=16) + ReLU
  - Head   : Conv1d(12 -> 1, k=1) -> signed int16 Q7.8 fault logit

Quantization (bit-exact parity with host/train_export_pl_tcn_int8.py):
  - Activations: signed int16 Q7.8 (scale = 256, clamped [-32768, 32767])
  - Weights    : signed int8  Q1.6 (scale = 64,  clamped [-127, 127])
  - Biases     : signed int32 (pre-scaled by 256 * 64 = 16384)
  - Layer shift: (acc + 32) >> 6 -> ReLU (hidden) -> int16 clamp

Three-way fair comparison on the exact same frozen held-out test split:
  - Baseline A: Classical sliding-window GLRT / Mahalanobis chi^2 detector
                (covariance estimated from healthy training sequences, threshold
                calibrated on validation split for matched FAR <= 1%).
  - Baseline B: Float64-Trained TCN (Sim-to-Silicon Gap) — trained ONLY on
                idealized Gaussian-noise synthetic trajectories, quantized to INT8,
                and evaluated on the frozen held-out silicon/mock-silicon test set.
  - Proposed  : Direct Silicon-Trained HIL TCN — identical architecture & INT8
                quantization trained directly on live ZUBoard 1CG DMA streams
                (or calibrated fixed-point mock-silicon streams in --mock mode).

Note:
  - Pure-NumPy bit-exact inference (`int8_fdi_forward_numpy`) and fallback STE-QAT
    NumPy trainer require zero PyTorch dependency (runs in lightweight CI venv).
  - Passing `--train-gpu` uses PyTorch `CausalDilatedFdiTCN` with CUDA QAT when
    available (e.g., `/gemini/gpu-dsp-ml-lab/.venv/bin/python` on RTX 5070).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "host"))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Optional: pure-NumPy inference & fallback trainer run in CI without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from host.train_export_pl_tcn_int8 import simulate_thermal_hysteresis

# ---------------------------------------------------------------------------
# Architecture & Fixed-Point Constants (matching train_export_pl_tcn_int8.py)
# ---------------------------------------------------------------------------

C_IN = 4
C_HID = 12
K_SZ = 3
DILATIONS: tuple[int, int, int] = (1, 4, 16)
RECEPTIVE_FIELD = 1 + (K_SZ - 1) * sum(DILATIONS)  # 43 steps

ACT_SCALE = 256.0  # Q7.8 signed int16
W_SCALE = 64.0     # Q1.6 signed int8 ([-127/64, +127/64])
BIAS_SCALE = int(ACT_SCALE * W_SCALE)  # 16384 (Q14)

FEATURE_NAMES: tuple[str, ...] = ("gx_res_dps", "gy_res_dps", "gz_res_dps", "dT_degC")
FEATURE_SCALES: np.ndarray = np.array([0.5, 0.5, 0.5, 16.0], dtype=np.float64)

FAULT_CLASSES: tuple[str, ...] = ("bias_step", "ramp_drift", "slew_freeze", "thermal_runaway")

WARMUP_STEPS = RECEPTIVE_FIELD  # 43 steps so full receptive field is populated
DEFAULT_FS_HZ = 100.0
DEFAULT_OUT_JSON = REPO_ROOT / "studies" / "ftrt_hil_fdi_bench.json"

# Exact hardware footprint counts
MACS_L1 = C_HID * C_IN * K_SZ      # 144
MACS_L2 = C_HID * C_HID * K_SZ     # 432
MACS_L3 = C_HID * C_HID * K_SZ     # 432
MACS_HEAD = C_HID                  # 12
TOTAL_WEIGHTS = MACS_L1 + MACS_L2 + MACS_L3 + MACS_HEAD  # 1,020 int8 weights
TOTAL_BIASES = C_HID + C_HID + C_HID + 1                 # 37 int32 biases
TOTAL_PARAMS = TOTAL_WEIGHTS + TOTAL_BIASES              # 1,057 params
WEIGHT_ROM_BYTES = TOTAL_WEIGHTS                         # 1,020 bytes
BIAS_ROM_BYTES = TOTAL_BIASES * 4                        # 148 bytes
TOTAL_ROM_BYTES = WEIGHT_ROM_BYTES + BIAS_ROM_BYTES      # 1,168 bytes


# ---------------------------------------------------------------------------
# Helpers: Feature Quantization, Git SHA, AUROC, Threshold Calibration
# ---------------------------------------------------------------------------


def _git_short_sha() -> str:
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


def quantize_features_q8(x_phys: np.ndarray) -> np.ndarray:
    """Convert physical features (..., C_IN, T) -> signed int16 Q7.8."""
    arr = np.asarray(x_phys, dtype=np.float64)
    if arr.ndim == 2:
        scaled = arr / FEATURE_SCALES[:, None]
    elif arr.ndim == 3:
        scaled = arr / FEATURE_SCALES[None, :, None]
    else:
        raise ValueError(f"Expected 2D (C_IN, T) or 3D (B, C_IN, T), got shape {arr.shape}")
    return np.clip(np.round(scaled * ACT_SCALE), -32768.0, 32767.0).astype(np.int16)


def features_q8_to_float(x_q8: np.ndarray) -> np.ndarray:
    """Convert signed int16 Q7.8 features back to normalized float32."""
    return (np.asarray(x_q8, dtype=np.float32) / np.float32(ACT_SCALE))


def _unpack_weights(weights_q6: dict[str, np.ndarray] | tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(weights_q6, dict):
        return (
            np.asarray(weights_q6["w1"], dtype=np.int8),
            np.asarray(weights_q6["w2"], dtype=np.int8),
            np.asarray(weights_q6["w3"], dtype=np.int8),
            np.asarray(weights_q6["wh"], dtype=np.int8).reshape(C_HID),
        )
    if len(weights_q6) != 4:
        raise ValueError(f"Expected 4 weight tensors (w1, w2, w3, wh), got {len(weights_q6)}")
    return (
        np.asarray(weights_q6[0], dtype=np.int8),
        np.asarray(weights_q6[1], dtype=np.int8),
        np.asarray(weights_q6[2], dtype=np.int8),
        np.asarray(weights_q6[3], dtype=np.int8).reshape(C_HID),
    )


def _unpack_biases(biases_q14: dict[str, np.ndarray] | tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(biases_q14, dict):
        return (
            np.asarray(biases_q14["b1"], dtype=np.int32),
            np.asarray(biases_q14["b2"], dtype=np.int32),
            np.asarray(biases_q14["b3"], dtype=np.int32),
            np.asarray(biases_q14["bh"], dtype=np.int32).reshape(1),
        )
    if len(biases_q14) != 4:
        raise ValueError(f"Expected 4 bias tensors (b1, b2, b3, bh), got {len(biases_q14)}")
    return (
        np.asarray(biases_q14[0], dtype=np.int32),
        np.asarray(biases_q14[1], dtype=np.int32),
        np.asarray(biases_q14[2], dtype=np.int32),
        np.asarray(biases_q14[3], dtype=np.int32).reshape(1),
    )


def _causal_conv1d_int(x_q8: np.ndarray, w_q6: np.ndarray, b_q14: np.ndarray, dilation: int, relu: bool) -> np.ndarray:
    """Exact integer causal Conv1d using int64 accumulation and `(acc + 32) >> 6`."""
    # x_q8: (B, C_in, T) int16; w_q6: (C_out, C_in, K_SZ) int8; b_q14: (C_out,) int32
    bsz, _cin, seq_len = x_q8.shape
    pad = (K_SZ - 1) * dilation
    xp = np.pad(x_q8.astype(np.int64), ((0, 0), (0, 0), (pad, 0)), mode="constant", constant_values=0)
    acc = np.broadcast_to(b_q14.astype(np.int64)[None, :, None], (bsz, w_q6.shape[0], seq_len)).copy()
    w64 = w_q6.astype(np.int64)
    for tap in range(K_SZ):
        x_slice = xp[:, :, tap * dilation : tap * dilation + seq_len]
        acc += np.einsum("oi,bit->bot", w64[:, :, tap], x_slice, optimize=True)
    shifted = (acc + 32) >> 6
    if relu:
        shifted = np.clip(shifted, 0, 32767)
    else:
        shifted = np.clip(shifted, -32768, 32767)
    return shifted.astype(np.int16)


def int8_fdi_forward_numpy(
    x_q8: np.ndarray,
    weights_q6: dict[str, np.ndarray] | tuple[np.ndarray, ...],
    biases_q14: dict[str, np.ndarray] | tuple[np.ndarray, ...],
) -> np.ndarray:
    """Pure-NumPy bit-exact INT8 causal dilated TCN inference.

    Matches `host/train_export_pl_tcn_int8.py` arithmetic exactly:
      - Q7.8 signed int16 activations ([-32768, 32767])
      - Q1.6 signed int8 weights ([-127, 127])
      - Q14 signed int32 biases
      - Exact `(acc + 32) >> 6` right shift, ReLU on hidden layers, int16 clamp.

    Args:
        x_q8: Signed int16 Q7.8 input tensor of shape `(C_IN, T)` or `(B, C_IN, T)`.
        weights_q6: Dict `{"w1","w2","w3","wh"}` or 4-tuple of int8 arrays.
        biases_q14: Dict `{"b1","b2","b3","bh"}` or 4-tuple of int32 arrays.

    Returns:
        Signed int16 Q7.8 fault logits of shape `(T,)` for 2D input or `(B, T)` for 3D input.
    """
    squeeze_batch = False
    x_arr = np.asarray(x_q8, dtype=np.int16)
    if x_arr.ndim == 2:
        x_arr = x_arr[None, :, :]
        squeeze_batch = True
    if x_arr.ndim != 3 or x_arr.shape[1] != C_IN:
        raise ValueError(f"Expected x_q8 shape (B, {C_IN}, T) or ({C_IN}, T), got {x_q8.shape}")

    w1, w2, w3, wh = _unpack_weights(weights_q6)
    b1, b2, b3, bh = _unpack_biases(biases_q14)

    h1 = _causal_conv1d_int(x_arr, w1, b1, DILATIONS[0], relu=True)
    h2 = _causal_conv1d_int(h1, w2, b2, DILATIONS[1], relu=True)
    h3 = _causal_conv1d_int(h2, w3, b3, DILATIONS[2], relu=True)

    # Head: 1x1 linear (12 -> 1), no ReLU so logits span negative (healthy) to positive (fault)
    acc_h = np.broadcast_to(bh.astype(np.int64)[None, :, None], (h3.shape[0], 1, h3.shape[2])).copy()
    acc_h += np.einsum("i,bit->bt", wh.astype(np.int64), h3.astype(np.int64), optimize=True)[:, None, :]
    logits_q8 = np.clip((acc_h + 32) >> 6, -32768, 32767).astype(np.int16).squeeze(1)

    return logits_q8[0] if squeeze_batch else logits_q8


def int8_fdi_streaming_reference(
    x_q8_seq: np.ndarray,
    weights_q6: dict[str, np.ndarray],
    biases_q14: dict[str, np.ndarray],
) -> np.ndarray:
    """Scalar cycle-equivalent ring-buffer reference matching RTL shift registers."""
    x_arr = np.asarray(x_q8_seq, dtype=np.int16)
    if x_arr.ndim != 2 or x_arr.shape[0] != C_IN:
        raise ValueError(f"Expected (C_IN={C_IN}, T), got {x_arr.shape}")
    seq_len = x_arr.shape[1]
    out_q8 = np.zeros(seq_len, dtype=np.int16)

    w1, w2, w3, wh = _unpack_weights(weights_q6)
    b1, b2, b3, bh = _unpack_biases(biases_q14)

    buf0 = np.zeros((3, C_IN), dtype=np.int16)
    buf1 = np.zeros((9, C_HID), dtype=np.int16)
    buf2 = np.zeros((33, C_HID), dtype=np.int16)

    for i in range(seq_len):
        buf0[1:] = buf0[:-1]
        buf0[0] = x_arr[:, i]

        h1 = np.zeros(C_HID, dtype=np.int16)
        for oc in range(C_HID):
            acc = int(b1[oc])
            for ic in range(C_IN):
                for tap in range(K_SZ):
                    age = (K_SZ - 1 - tap) * DILATIONS[0]
                    acc += int(buf0[age, ic]) * int(w1[oc, ic, tap])
            v = (acc + 32) >> 6
            h1[oc] = max(0, min(32767, v))

        buf1[1:] = buf1[:-1]
        buf1[0] = h1

        h2 = np.zeros(C_HID, dtype=np.int16)
        for oc in range(C_HID):
            acc = int(b2[oc])
            for ic in range(C_HID):
                for tap in range(K_SZ):
                    age = (K_SZ - 1 - tap) * DILATIONS[1]
                    acc += int(buf1[age, ic]) * int(w2[oc, ic, tap])
            v = (acc + 32) >> 6
            h2[oc] = max(0, min(32767, v))

        buf2[1:] = buf2[:-1]
        buf2[0] = h2

        h3 = np.zeros(C_HID, dtype=np.int16)
        for oc in range(C_HID):
            acc = int(b3[oc])
            for ic in range(C_HID):
                for tap in range(K_SZ):
                    age = (K_SZ - 1 - tap) * DILATIONS[2]
                    acc += int(buf2[age, ic]) * int(w3[oc, ic, tap])
            v = (acc + 32) >> 6
            h3[oc] = max(0, min(32767, v))

        acc_h = int(bh[0])
        for ic in range(C_HID):
            acc_h += int(h3[ic]) * int(wh[ic])
        vh = (acc_h + 32) >> 6
        out_q8[i] = max(-32768, min(32767, vh))

    return out_q8


def q8_logits_to_prob(logits_q8: np.ndarray) -> np.ndarray:
    """Map signed int16 Q7.8 logits to fault probability in [0, 1]."""
    z = np.clip(np.asarray(logits_q8, dtype=np.float64) / ACT_SCALE, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# PyTorch Module (Optional — used when torch is installed / --train-gpu)
# ---------------------------------------------------------------------------

_NN_MODULE = nn.Module if nn is not None else object


class CausalDilatedFdiTCN(_NN_MODULE):  # type: ignore[misc,valid-type]
    """Strictly causal 3-layer dilated TCN for INT8 gyro FDI (1,020 MACs/step)."""

    def __init__(self) -> None:
        if nn is None:
            raise RuntimeError("PyTorch is not installed; use int8_fdi_forward_numpy / NumpyFdiTCNTrainer instead.")
        super().__init__()
        self.c1 = nn.Conv1d(C_IN, C_HID, K_SZ, dilation=DILATIONS[0], bias=True)
        self.c2 = nn.Conv1d(C_HID, C_HID, K_SZ, dilation=DILATIONS[1], bias=True)
        self.c3 = nn.Conv1d(C_HID, C_HID, K_SZ, dilation=DILATIONS[2], bias=True)
        self.head = nn.Conv1d(C_HID, 1, 1, bias=True)

        # Moderate initialization keeps activations and weights inside Q7.8 / Q1.6 range
        for m in (self.c1, self.c2, self.c3, self.head):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            m.weight.data.mul_(0.55).clamp_(-1.4, 1.4)
            nn.init.zeros_(m.bias)

    @staticmethod
    def _q_weight(w: "torch.Tensor") -> "torch.Tensor":
        w_q = torch.clamp(torch.round(w * W_SCALE), -127.0, 127.0) / W_SCALE
        return w + (w_q - w).detach()

    @staticmethod
    def _q_act(x: "torch.Tensor") -> "torch.Tensor":
        x_q = torch.clamp(torch.round(x * ACT_SCALE), -32768.0, 32767.0) / ACT_SCALE
        return x + (x_q - x).detach()

    def forward(self, x: "torch.Tensor", qat: bool = False) -> "torch.Tensor":
        for conv, dil in ((self.c1, DILATIONS[0]), (self.c2, DILATIONS[1]), (self.c3, DILATIONS[2])):
            pad = (K_SZ - 1) * dil
            xp = F.pad(x, (pad, 0))
            w = self._q_weight(conv.weight) if qat else conv.weight
            x = F.relu(F.conv1d(xp, w, conv.bias, dilation=dil))
            if qat:
                x = self._q_act(x)
        wh = self._q_weight(self.head.weight) if qat else self.head.weight
        y = F.conv1d(x, wh, self.head.bias)
        return y.squeeze(1)


def quantize_torch_fdi_model(model: CausalDilatedFdiTCN) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Extract bit-exact Q1.6 int8 weights and Q14 int32 biases from PyTorch model."""
    def q_w(t: Any) -> np.ndarray:
        return np.clip(np.round(t.detach().cpu().numpy() * W_SCALE), -127, 127).astype(np.int8)

    def q_b(t: Any) -> np.ndarray:
        return np.round(t.detach().cpu().numpy() * BIAS_SCALE).astype(np.int32)

    weights = {
        "w1": q_w(model.c1.weight),
        "w2": q_w(model.c2.weight),
        "w3": q_w(model.c3.weight),
        "wh": q_w(model.head.weight).reshape(C_HID),
    }
    biases = {
        "b1": q_b(model.c1.bias),
        "b2": q_b(model.c2.bias),
        "b3": q_b(model.c3.bias),
        "bh": q_b(model.head.bias).reshape(1),
    }
    return weights, biases


def verify_int8_parity_numpy(
    x_q8: np.ndarray,
    weights_q6: dict[str, np.ndarray],
    biases_q14: dict[str, np.ndarray],
    n_check_seqs: int = 3,
) -> dict[str, int]:
    """Verify 0-LSB parity between vectorized NumPy, scalar ring-buffer, and optional PyTorch."""
    x_arr = np.asarray(x_q8, dtype=np.int16)
    if x_arr.ndim == 2:
        x_arr = x_arr[None, :, :]
    vec_out = int8_fdi_forward_numpy(x_arr[:n_check_seqs], weights_q6, biases_q14)
    max_stream_diff = 0
    for i in range(min(n_check_seqs, x_arr.shape[0])):
        stream_out = int8_fdi_streaming_reference(x_arr[i], weights_q6, biases_q14)
        diff = int(np.max(np.abs(vec_out[i].astype(np.int32) - stream_out.astype(np.int32))))
        max_stream_diff = max(max_stream_diff, diff)

    max_torch_diff = 0
    if torch is not None:
        # Compare against exact integer arithmetic executed via torch.nn.functional
        def _t_conv(xt: "torch.Tensor", w: np.ndarray, b: np.ndarray, dil: int, relu: bool) -> "torch.Tensor":
            pad = (K_SZ - 1) * dil
            xp = F.pad(xt, (pad, 0))
            wt = torch.from_numpy(w.astype(np.float64))
            bt = torch.from_numpy(b.astype(np.float64))
            acc = F.conv1d(xp, wt, bt, dilation=dil)
            sh = torch.floor((acc + 32.0) / 64.0)
            if relu:
                return torch.clamp(sh, 0.0, 32767.0)
            return torch.clamp(sh, -32768.0, 32767.0)

        with torch.no_grad():
            xt = torch.from_numpy(x_arr[:n_check_seqs].astype(np.float64))
            h1 = _t_conv(xt, weights_q6["w1"], biases_q14["b1"], DILATIONS[0], True)
            h2 = _t_conv(h1, weights_q6["w2"], biases_q14["b2"], DILATIONS[1], True)
            h3 = _t_conv(h2, weights_q6["w3"], biases_q14["b3"], DILATIONS[2], True)
            wh = torch.from_numpy(weights_q6["wh"].astype(np.float64).reshape(1, C_HID, 1))
            bh = torch.from_numpy(biases_q14["bh"].astype(np.float64).reshape(1))
            yh = torch.clamp(torch.floor((F.conv1d(h3, wh, bh) + 32.0) / 64.0), -32768.0, 32767.0)
            t_out = yh.squeeze(1).numpy().astype(np.int16)
            max_torch_diff = int(np.max(np.abs(vec_out.astype(np.int32) - t_out.astype(np.int32))))

    return {
        "max_lsb_diff": max(max_stream_diff, max_torch_diff),
        "streaming_vs_vectorized_max_lsb": max_stream_diff,
        "pytorch_vs_numpy_max_lsb": max_torch_diff,
    }


def verify_strict_causality(
    weights_q6: dict[str, np.ndarray],
    biases_q14: dict[str, np.ndarray],
    seq_len: int = 128,
    cut_idx: int = 64,
    seed: int = 7,
) -> dict[str, Any]:
    """Verify altering inputs at t >= cut_idx causes zero change to logits at t < cut_idx."""
    rng = np.random.default_rng(seed)
    x_a = rng.integers(-4096, 4096, size=(2, C_IN, seq_len), dtype=np.int16)
    x_b = x_a.copy()
    x_b[:, :, cut_idx:] = rng.integers(-16000, 16000, size=(2, C_IN, seq_len - cut_idx), dtype=np.int16)
    y_a = int8_fdi_forward_numpy(x_a, weights_q6, biases_q14)
    y_b = int8_fdi_forward_numpy(x_b, weights_q6, biases_q14)
    max_prefix_diff = int(np.max(np.abs(y_a[:, :cut_idx].astype(np.int32) - y_b[:, :cut_idx].astype(np.int32))))
    max_suffix_diff = int(np.max(np.abs(y_a[:, cut_idx:].astype(np.int32) - y_b[:, cut_idx:].astype(np.int32))))
    return {
        "pass": bool(max_prefix_diff == 0),
        "cut_idx": int(cut_idx),
        "max_prefix_lsb_diff": max_prefix_diff,
        "max_suffix_lsb_diff": max_suffix_diff,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy STE-QAT Trainer (Exact CausalDilatedFdiTCN, Zero PyTorch Req.)
# ---------------------------------------------------------------------------


def _adam_step(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step: int,
    lr: float,
    wd: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if wd > 0.0:
        param = param * (1.0 - lr * wd)
    m = beta1 * m + (1.0 - beta1) * grad
    v = beta2 * v + (1.0 - beta2) * (grad * grad)
    m_hat = m / (1.0 - beta1**step)
    v_hat = v / (1.0 - beta2**step)
    param = param - lr * m_hat / (np.sqrt(v_hat) + eps)
    return param, m, v


def _conv1d_fwd_f32(x: np.ndarray, w: np.ndarray, b: np.ndarray, dil: int) -> tuple[np.ndarray, np.ndarray]:
    pad = (K_SZ - 1) * dil
    t = x.shape[2]
    xp = np.pad(x, ((0, 0), (0, 0), (pad, 0)), mode="constant", constant_values=0.0)
    y = np.broadcast_to(b[None, :, None], (x.shape[0], w.shape[0], t)).copy()
    for tap in range(K_SZ):
        y += np.einsum("oi,bit->bot", w[:, :, tap], xp[:, :, tap * dil : tap * dil + t], optimize=True)
    return y, xp


def _conv1d_bwd_f32(dy: np.ndarray, xp: np.ndarray, w: np.ndarray, dil: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = dy.shape[2]
    pad = (K_SZ - 1) * dil
    db = np.sum(dy, axis=(0, 2))
    dw = np.zeros_like(w)
    dxp = np.zeros_like(xp)
    for tap in range(K_SZ):
        x_sl = xp[:, :, tap * dil : tap * dil + t]
        dw[:, :, tap] = np.einsum("bot,bit->oi", dy, x_sl, optimize=True)
        dxp[:, :, tap * dil : tap * dil + t] += np.einsum("oi,bot->bit", w[:, :, tap], dy, optimize=True)
    return dxp[:, :, pad:], dw, db


def train_fdi_tcn_numpy(
    x_tr_q8: np.ndarray,
    y_tr: np.ndarray,
    *,
    epochs: int = 90,
    batch_size: int = 24,
    lr: float = 0.015,
    seed: int = 2026,
    warmup: int = WARMUP_STEPS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Train exact CausalDilatedFdiTCN architecture with STE-QAT in pure NumPy."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    x_all = features_q8_to_float(x_tr_q8)
    y_all = np.asarray(y_tr, dtype=np.float32)
    n_seq, _cin, seq_len = x_all.shape

    def _init_w(oc: int, ic: int, k: int) -> np.ndarray:
        std = math.sqrt(2.0 / (ic * k)) * 0.48
        return np.clip(rng.normal(0.0, std, size=(oc, ic, k)).astype(np.float32), -1.2, 1.2)

    params: dict[str, np.ndarray] = {
        "w1": _init_w(C_HID, C_IN, K_SZ),
        "b1": np.zeros(C_HID, dtype=np.float32),
        "w2": _init_w(C_HID, C_HID, K_SZ),
        "b2": np.zeros(C_HID, dtype=np.float32),
        "w3": _init_w(C_HID, C_HID, K_SZ),
        "b3": np.zeros(C_HID, dtype=np.float32),
        "wh": np.clip(rng.normal(0.0, math.sqrt(1.0 / C_HID) * 0.6, size=(C_HID,)).astype(np.float32), -1.2, 1.2),
        "bh": np.array([-1.0], dtype=np.float32),
    }
    m_st = {k: np.zeros_like(v) for k, v in params.items()}
    v_st = {k: np.zeros_like(v) for k, v in params.items()}

    # Positive class weighting for balanced FAR/MDR boundary
    pos_frac = float(np.mean(y_all[:, warmup:]))
    pos_w = float(np.clip((1.0 - pos_frac) / max(pos_frac, 1e-3), 0.7, 2.5))

    mask = np.zeros((1, seq_len), dtype=np.float32)
    mask[:, warmup:] = 1.0

    step = 0
    loss_hist: list[float] = []
    qat_start = int(0.45 * epochs)

    for ep in range(epochs):
        perm = rng.permutation(n_seq)
        use_qat = ep >= qat_start
        ep_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1))))
        ep_loss = 0.0
        n_batches = 0

        for start in range(0, n_seq, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_all[idx]
            yb = y_all[idx]
            bsz = xb.shape[0]
            step += 1

            def _qw(w: np.ndarray) -> np.ndarray:
                if not use_qat:
                    return w
                return np.clip(np.round(w * W_SCALE), -127.0, 127.0).astype(np.float32) / np.float32(W_SCALE)

            w1_e, w2_e, w3_e, wh_e = _qw(params["w1"]), _qw(params["w2"]), _qw(params["w3"]), _qw(params["wh"])

            def _qa(a: np.ndarray) -> np.ndarray:
                if not use_qat:
                    return a
                return np.clip(np.round(a * ACT_SCALE), 0.0, 32767.0).astype(np.float32) / np.float32(ACT_SCALE)

            z1, xp0 = _conv1d_fwd_f32(xb, w1_e, params["b1"], DILATIONS[0])
            a1 = _qa(np.maximum(z1, 0.0))
            z2, xp1 = _conv1d_fwd_f32(a1, w2_e, params["b2"], DILATIONS[1])
            a2 = _qa(np.maximum(z2, 0.0))
            z3, xp2 = _conv1d_fwd_f32(a2, w3_e, params["b3"], DILATIONS[2])
            a3 = _qa(np.maximum(z3, 0.0))

            logits = np.einsum("i,bit->bt", wh_e, a3, optimize=True) + params["bh"][0]
            logits_c = np.clip(logits, -20.0, 20.0)
            probs = 1.0 / (1.0 + np.exp(-logits_c))

            # Weighted BCE loss on active region t >= warmup
            w_sample = mask * np.where(yb > 0.5, pos_w, 1.0)
            denom = float(np.sum(w_sample)) + 1e-6
            bce = -(yb * np.log(probs + 1e-7) + (1.0 - yb) * np.log(1.0 - probs + 1e-7))
            ep_loss += float(np.sum(bce * w_sample) / denom)
            n_batches += 1

            dlogits = (probs - yb) * w_sample / denom
            grads: dict[str, np.ndarray] = {}
            grads["bh"] = np.array([np.sum(dlogits)], dtype=np.float32)
            grads["wh"] = np.einsum("bt,bit->i", dlogits, a3, optimize=True)
            da3 = np.einsum("i,bt->bit", wh_e, dlogits, optimize=True)

            dz3 = da3 * (z3 > 0.0)
            da2, grads["w3"], grads["b3"] = _conv1d_bwd_f32(dz3, xp2, w3_e, DILATIONS[2])
            dz2 = da2 * (z2 > 0.0)
            da1, grads["w2"], grads["b2"] = _conv1d_bwd_f32(dz2, xp1, w2_e, DILATIONS[1])
            dz1 = da1 * (z1 > 0.0)
            _dx0, grads["w1"], grads["b1"] = _conv1d_bwd_f32(dz1, xp0, w1_e, DILATIONS[0])

            for k in params:
                g = np.clip(grads[k], -5.0, 5.0)
                wd = 5e-4 if k.startswith("w") else 0.0
                params[k], m_st[k], v_st[k] = _adam_step(params[k], g, m_st[k], v_st[k], step, ep_lr, wd=wd)
                if k.startswith("w"):
                    params[k] = np.clip(params[k], -127.0 / W_SCALE, 127.0 / W_SCALE)

        loss_hist.append(round(ep_loss / max(n_batches, 1), 5))

    # Quantize to exact bit-exact int8/int32 tensors
    weights_q6 = {
        k: np.clip(np.round(params[k] * W_SCALE), -127, 127).astype(np.int8)
        for k in ("w1", "w2", "w3", "wh")
    }
    biases_q14 = {
        k: np.round(params[k] * BIAS_SCALE).astype(np.int32)
        for k in ("b1", "b2", "b3", "bh")
    }
    wall_s = time.perf_counter() - t0
    return weights_q6, biases_q14, {
        "backend": "numpy_ste_qat",
        "device": "cpu",
        "epochs": epochs,
        "final_loss": loss_hist[-1] if loss_hist else None,
        "loss_start": loss_hist[0] if loss_hist else None,
        "train_wall_s": round(wall_s, 3),
    }


def train_fdi_tcn_pytorch(
    x_tr_q8: np.ndarray,
    y_tr: np.ndarray,
    *,
    epochs: int = 160,
    batch_size: int = 32,
    lr: float = 6e-3,
    seed: int = 2026,
    use_gpu: bool = True,
    warmup: int = WARMUP_STEPS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Train exact CausalDilatedFdiTCN using PyTorch STE-QAT (CUDA when available)."""
    assert torch is not None
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

    x_all = torch.from_numpy(features_q8_to_float(x_tr_q8)).to(device)
    y_all = torch.from_numpy(np.asarray(y_tr, dtype=np.float32)).to(device)
    n_seq, _cin, seq_len = x_all.shape

    model = CausalDilatedFdiTCN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.08)

    pos_frac = float(torch.mean(y_all[:, warmup:]).item())
    pos_w = torch.tensor(float(np.clip((1.0 - pos_frac) / max(pos_frac, 1e-3), 0.7, 2.5)), device=device)

    mask = torch.zeros((1, seq_len), dtype=torch.float32, device=device)
    mask[:, warmup:] = 1.0

    qat_start = int(0.45 * epochs)
    loss_hist: list[float] = []

    for ep in range(epochs):
        perm = torch.randperm(n_seq, device=device)
        qat = ep >= qat_start
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_seq, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_all[idx]
            yb = y_all[idx]
            logits = model(xb, qat=qat)
            per_el = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w, reduction="none")
            loss = (per_el * mask).sum() / (mask.sum() * xb.shape[0] + 1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
            if qat:
                with torch.no_grad():
                    for m in (model.c1, model.c2, model.c3, model.head):
                        m.weight.clamp_(-127.0 / W_SCALE, 127.0 / W_SCALE)
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        loss_hist.append(round(ep_loss / max(n_batches, 1), 5))

    if device.type == "cuda":
        torch.cuda.synchronize()
    weights_q6, biases_q14 = quantize_torch_fdi_model(model)
    wall_s = time.perf_counter() - t0
    return weights_q6, biases_q14, {
        "backend": f"pytorch_{device.type}",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "epochs": epochs,
        "final_loss": loss_hist[-1] if loss_hist else None,
        "loss_start": loss_hist[0] if loss_hist else None,
        "train_wall_s": round(wall_s, 3),
    }


# ---------------------------------------------------------------------------
# Baseline A: Classical Sliding-Window GLRT / Mahalanobis chi^2 Detector
# ---------------------------------------------------------------------------


class SlidingWindowGLRT:
    """Classical sliding-window generalized likelihood ratio (Mahalanobis chi^2) detector.

    Estimates healthy 3-axis gyro residual mean and Ledoit-Wolf shrunk covariance
    strictly on healthy training sequences, then computes the causal mean-shift
    GLRT statistic over a window of length `window` steps:
        T_GLRT(t) = W * (r_bar(t) - mu)^T * Sigma^{-1} * (r_bar(t) - mu)
    which follows chi^2_3 under H0 (uncorrelated Gaussian noise).
    """

    def __init__(self, window: int = 12, shrinkage: float = 0.05) -> None:
        self.window = int(window)
        self.shrinkage = float(shrinkage)
        self.mu = np.zeros(3, dtype=np.float64)
        self.cov_inv = np.eye(3, dtype=np.float64)

    def fit(self, gyro_healthy_dps: np.ndarray) -> "SlidingWindowGLRT":
        """Fit baseline mean & covariance on healthy sequences (N, T, 3)."""
        flat = np.asarray(gyro_healthy_dps, dtype=np.float64).reshape(-1, 3)
        self.mu = np.mean(flat, axis=0)
        centered = flat - self.mu[None, :]
        cov = (centered.T @ centered) / max(len(flat) - 1, 1)
        diag_cov = np.diag(np.maximum(np.diag(cov), 1e-10))
        cov_shrunk = (1.0 - self.shrinkage) * cov + self.shrinkage * diag_cov + 1e-10 * np.eye(3)
        self.cov_inv = np.linalg.inv(cov_shrunk)
        return self

    def score_batch(self, gyro_dps: np.ndarray) -> np.ndarray:
        """Compute strictly causal GLRT chi^2 score (B, T) for gyro residuals (B, T, 3)."""
        arr = np.asarray(gyro_dps, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None, :, :]
            squeeze = True
        else:
            squeeze = False
        bsz, seq_len, _ = arr.shape
        r = arr - self.mu[None, None, :]

        # Causal boxcar average of length W via cumulative sum
        csum = np.zeros((bsz, seq_len + 1, 3), dtype=np.float64)
        csum[:, 1:, :] = np.cumsum(r, axis=1)
        idx_hi = np.arange(1, seq_len + 1)
        idx_lo = np.maximum(0, idx_hi - self.window)
        counts = (idx_hi - idx_lo).astype(np.float64)[None, :, None]
        r_bar = (csum[:, idx_hi, :] - csum[:, idx_lo, :]) / counts

        # Quadratic form: W_eff * r_bar^T * Sigma^{-1} * r_bar
        quad = np.einsum("bti,ij,btj->bt", r_bar, self.cov_inv, r_bar, optimize=True)
        scores = quad * counts[:, :, 0]
        return scores[0] if squeeze else scores


class TempRegressedGLRT:
    """Baseline A2: Temperature-regressed 4-channel GLRT ([gx, gy, gz, dT] + dT_dot).

    Fits a causal Ridge-regularized linear thermal model
        g_hat(t) = W_0 + W_1 * dT(t) + W_2 * dT_dot(t)
    strictly on healthy training sequences, subtracts g_hat(t) from the 3-axis gyro
    residual, and applies SlidingWindowGLRT to the temperature-regressed residuals.
    Isolates nonlinear hysteretic memory gains of the Causal TCN from raw dT observability.
    """

    def __init__(self, window: int = 12, shrinkage: float = 0.05, ridge: float = 1e-4) -> None:
        self.ridge = float(ridge)
        self.beta = np.zeros((3, 3), dtype=np.float64)  # [1, dT, dT_dot] -> [gx, gy, gz]
        self.glrt = SlidingWindowGLRT(window=window, shrinkage=shrinkage)

    @staticmethod
    def _design_matrix(dT_c: np.ndarray) -> np.ndarray:
        arr = np.asarray(dT_c, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        dT_dot = np.diff(arr, axis=1, prepend=arr[:, :1])
        ones = np.ones_like(arr)
        return np.stack([ones, arr, dT_dot], axis=-1)  # (B, T, 3)

    def fit(self, gyro_healthy_dps: np.ndarray, dT_healthy_c: np.ndarray) -> "TempRegressedGLRT":
        x = self._design_matrix(dT_healthy_c).reshape(-1, 3)
        y = np.asarray(gyro_healthy_dps, dtype=np.float64).reshape(-1, 3)
        xtx = x.T @ x + self.ridge * np.eye(3, dtype=np.float64)
        self.beta = np.linalg.solve(xtx, x.T @ y)
        pred = (self._design_matrix(dT_healthy_c) @ self.beta)
        resid = np.asarray(gyro_healthy_dps, dtype=np.float64) - pred
        self.glrt.fit(resid)
        return self

    def score_batch(self, gyro_dps: np.ndarray, dT_c: np.ndarray) -> np.ndarray:
        arr = np.asarray(gyro_dps, dtype=np.float64)
        squeeze = arr.ndim == 2
        if squeeze:
            arr = arr[None, :, :]
        pred = self._design_matrix(dT_c) @ self.beta
        scores = self.glrt.score_batch(arr - pred)
        return scores[0] if squeeze else scores


# ---------------------------------------------------------------------------
# Realistic Thermal Cycles, Silicon vs. Idealized Residuals & Fault Injection
# ---------------------------------------------------------------------------


def _generate_thermal_profile(seq_len: int, rng: np.random.Generator, aggressive: bool = False) -> np.ndarray:
    """Generate a realistic 25->55->25 C style dynamic thermal delta-T curve [degC]."""
    t = np.arange(seq_len, dtype=np.float64)
    mode = int(rng.integers(0, 3))
    scale = rng.uniform(14.0, 32.0) if aggressive else rng.uniform(5.0, 22.0)
    if mode == 0:
        # Fast heating ramp + slow exponential soak/cool
        t0 = int(rng.integers(15, max(16, seq_len // 3)))
        dur = int(rng.integers(25, max(26, seq_len // 3)))
        dT = np.zeros(seq_len, dtype=np.float64)
        cur = 0.0
        for i in range(seq_len):
            if t0 <= i < t0 + dur:
                cur = min(40.0, cur + scale / max(dur * 0.65, 1.0))
            elif i >= t0 + dur:
                cur *= 0.965
            dT[i] = cur
        return dT
    if mode == 1:
        # Oscillatory multi-tone thermal transient
        f1 = rng.uniform(0.008, 0.025)
        f2 = rng.uniform(0.025, 0.055)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        return np.clip(
            scale * (0.5 - 0.5 * np.cos(2.0 * math.pi * f1 * t)) + 0.28 * scale * np.sin(2.0 * math.pi * f2 * t + ph),
            -18.0,
            40.0,
        )
    # Asymmetric pulse + cool plateau
    t0 = int(rng.integers(20, max(21, seq_len // 2)))
    dT = np.zeros(seq_len, dtype=np.float64)
    dT[t0:] = scale * (1.0 - np.exp(-(t[t0:] - t0) / rng.uniform(14.0, 36.0)))
    return dT


def generate_ideal_float64_streams(
    seeds: list[int],
    seq_len: int,
    fs_hz: float = DEFAULT_FS_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate idealized Gaussian-noise gyro residuals (N, T, 3) + dT (N, T).

    Represents what a naive sim-only neural FDI model sees in float64 training:
    clean white ARW + tiny smooth RRW + mild linear thermal sensitivity, with ZERO
    48-bit Strang lock-in quantization, colored spur residuals, thermal hysteresis
    lag, heavy-tail glitches, or slew-coupling artifacts.
    """
    n = len(seeds)
    dt = 1.0 / fs_hz
    gyro = np.zeros((n, seq_len, 3), dtype=np.float64)
    dT_all = np.zeros((n, seq_len), dtype=np.float64)

    for i, s in enumerate(seeds):
        rng = np.random.default_rng(int(s))
        arw_std = 0.0045 / math.sqrt(dt) * 0.22  # ~0.010 dps RMS clean Gaussian floor
        rrw_std = 5.0e-5 * math.sqrt(dt)
        rw = np.cumsum(rng.normal(0.0, rrw_std, size=(seq_len, 3)), axis=0)
        dT = _generate_thermal_profile(seq_len, rng, aggressive=False)
        # Naive model assumes simple small linear temp coefficient only
        lin_coeff = rng.normal(0.0, 0.0005, size=3)
        gyro[i] = rw + rng.normal(0.0, arw_std, size=(seq_len, 3)) + dT[:, None] * lin_coeff[None, :]
        dT_all[i] = dT
    return gyro, dT_all


def generate_mock_silicon_streams(
    seeds: list[int],
    seq_len: int,
    fs_hz: float = DEFAULT_FS_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic fixed-point mock-silicon gyro residuals (N, T, 3) + dT (N, T).

    Models the dominant physical discrepancies between idealized float64 training
    and ZUBoard 1CG PL silicon:
      - Higher colored AR(1) lock-in / 2f0 demod residual
      - Discrete Q12-like fixed-point rounding quantization steps
      - Uncompensated DRG thermal hysteresis lag driven by dT (using exact
        `simulate_thermal_hysteresis` physics from `train_export_pl_tcn_int8.py`)
      - Occasional heavy-tail 1–2 sample silicon glitches (e.g., clock/DMA spur)
      - Cross-axis thermal drift coupling and turn-on bias scatter.
    """
    n = len(seeds)
    dt = 1.0 / fs_hz
    gyro = np.zeros((n, seq_len, 3), dtype=np.float64)
    dT_all = np.zeros((n, seq_len), dtype=np.float64)

    q_step = 0.015625  # 1/64 dps effective coarse lock-in residual quantization step

    for i, s in enumerate(seeds):
        rng = np.random.default_rng(int(s) + 50_000)
        # Realistic silicon base noise (ARW + RRW)
        arw_std = 0.018 / math.sqrt(dt) * 0.16  # ~0.029 dps RMS
        rrw_std = 2.5e-4 * math.sqrt(dt)
        white = rng.normal(0.0, arw_std, size=(seq_len, 3))
        # Colored AR(1) residual (models 3-stage Erlang lock-in LPF correlation)
        col = np.zeros((seq_len, 3), dtype=np.float64)
        phi = 0.72
        for k in range(1, seq_len):
            col[k] = phi * col[k - 1] + math.sqrt(1.0 - phi * phi) * white[k]
        rw = np.cumsum(rng.normal(0.0, rrw_std, size=(seq_len, 3)), axis=0)

        # Uncompensated thermal-hysteresis loop lag driven by vigorous dT cycles
        dT = _generate_thermal_profile(seq_len, rng, aggressive=True)
        hyst_dph = simulate_thermal_hysteresis(dT)
        hyst_dps = hyst_dph / 3600.0
        # Amplify realistic uncompensated PL transient thermal hysteresis residual (~0.10-0.28 dps peak!)
        hyst_axis_gain = rng.uniform(4.5, 11.5, size=3) * rng.choice([-1.0, 1.0], size=3)
        hyst_term = hyst_dps[:, None] * hyst_axis_gain[None, :]

        # Subtle periodic 2f0 demod ripple / spur
        t_idx = np.arange(seq_len, dtype=np.float64)
        f_spur = rng.uniform(0.07, 0.14)
        spur = 0.022 * np.sin(2.0 * math.pi * f_spur * t_idx[:, None] + rng.uniform(0.0, 6.28, size=(1, 3)))

        # Turn-on bias scatter (small post-selfcal residual)
        turnon = rng.normal(0.0, 0.022, size=(1, 3))

        # Sparse heavy-tail 1-2 sample silicon glitches (stresses FAR of Float64-trained model!)
        glitches = np.zeros((seq_len, 3), dtype=np.float64)
        n_glitches = int(rng.integers(1, 5))
        for _ in range(n_glitches):
            gk = int(rng.integers(5, seq_len - 3))
            gax = int(rng.integers(0, 3))
            gamp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.42))
            glitches[gk, gax] += gamp
            if rng.random() < 0.4:
                glitches[gk + 1, gax] += 0.55 * gamp

        raw = turnon + rw + col + hyst_term + spur + glitches
        # Apply discrete fixed-point rounding quantization
        gyro[i] = np.round(raw / q_step) * q_step
        dT_all[i] = dT
    return gyro, dT_all


def apply_mission_thermal_hysteresis_to_silicon(
    gyro_hw_dps: np.ndarray,
    dT_all: np.ndarray,
    seeds: list[int],
) -> np.ndarray:
    """Superimpose uncompensated mission thermal-hysteresis transient onto live PL DMA streams."""
    out = np.asarray(gyro_hw_dps, dtype=np.float64).copy()
    for i, s in enumerate(seeds):
        rng = np.random.default_rng(int(s) + 77_000)
        hyst_dps = simulate_thermal_hysteresis(dT_all[i]) / 3600.0
        gain = rng.uniform(4.5, 11.5, size=3) * rng.choice([-1.0, 1.0], size=3)
        out[i] += hyst_dps[:, None] * gain[None, :]
    return out


def build_labeled_fdi_dataset(
    gyro_base_dps: np.ndarray,
    dT_all: np.ndarray,
    seeds: list[int],
    *,
    fs_hz: float = DEFAULT_FS_HZ,
    fault_frac: float = 0.5,
    mode_tag: str = "silicon",
) -> dict[str, Any]:
    """Inject balanced gyro faults into base residual streams and quantize to Q7.8.

    Fault classes (balanced across faulted sequences):
      0: `bias_step`       — sudden step bias jump (±0.28..±1.40 dps)
      1: `ramp_drift`      — insidious linear ramp drift (0.18..0.65 dps/s)
      2: `slew_freeze`     — output freezes on a stuck value while rate oscillates
      3: `thermal_runaway` — accelerating runaway uncorrelated with normal temp curve
    """
    n, seq_len, _ = gyro_base_dps.shape
    gyro_f = np.asarray(gyro_base_dps, dtype=np.float64).copy()
    labels = np.zeros((n, seq_len), dtype=np.float32)
    fault_types: list[str] = []
    onset_indices = np.full(n, -1, dtype=np.int32)
    dt = 1.0 / fs_hz

    for i, s in enumerate(seeds):
        rng = np.random.default_rng(int(s) + 91_000)
        is_fault = (i % 2 == 1) if abs(fault_frac - 0.5) < 1e-6 else (rng.random() < fault_frac)
        if not is_fault:
            fault_types.append("healthy")
            continue

        f_cls = FAULT_CLASSES[(i // 2) % len(FAULT_CLASSES)]
        fault_types.append(f_cls)
        lo_on = max(WARMUP_STEPS + 10, int(0.28 * seq_len))
        hi_on = max(lo_on + 5, int(0.58 * seq_len))
        t0 = int(rng.integers(lo_on, hi_on))
        onset_indices[i] = t0
        ax = int(rng.integers(0, 3))
        sgn = float(rng.choice([-1.0, 1.0]))
        steps_post = seq_len - t0
        t_post = np.arange(steps_post, dtype=np.float64) * dt

        if f_cls == "bias_step":
            amp = rng.uniform(0.28, 1.40) if mode_tag != "ideal" else rng.uniform(0.35, 1.60)
            gyro_f[i, t0:, ax] += sgn * amp
        elif f_cls == "ramp_drift":
            slope = rng.uniform(0.35, 1.15)  # dps/s
            gyro_f[i, t0:, ax] += sgn * slope * t_post
        elif f_cls == "slew_freeze":
            # Simulate stuck register under a dynamic body maneuver discrepancy
            stuck_val = float(gyro_f[i, t0 - 1, ax])
            # Residual discrepancy appears as missing maneuver rate delta (~0.35-1.2 dps burst)
            maneuver_err = sgn * rng.uniform(0.35, 1.10) * (1.0 - np.exp(-t_post / 0.12))
            maneuver_err += 0.18 * np.sin(2.0 * math.pi * rng.uniform(1.2, 2.8) * t_post)
            gyro_f[i, t0:, ax] = stuck_val + maneuver_err
        else:  # thermal_runaway
            # Exponentially growing bias drift runaway (often confused by naive models)
            amp = rng.uniform(0.22, 0.55)
            tau = rng.uniform(0.25, 0.55)
            gyro_f[i, t0:, ax] += sgn * amp * (np.exp(np.minimum(t_post / tau, 2.4)) - 1.0) * 0.45

        labels[i, t0:] = 1.0

    # Assemble (N, C_IN, T) physical tensor and quantize to Q7.8
    x_phys = np.zeros((n, C_IN, seq_len), dtype=np.float64)
    x_phys[:, 0:3, :] = np.transpose(gyro_f, (0, 2, 1))
    x_phys[:, 3, :] = dT_all
    x_q8 = quantize_features_q8(x_phys)

    return {
        "x_phys": x_phys,
        "x_q8": x_q8,
        "gyro_dps": gyro_f,
        "dT_degC": dT_all,
        "labels": labels,
        "fault_types": fault_types,
        "onset_indices": onset_indices,
        "seeds": [int(s) for s in seeds],
    }


# ---------------------------------------------------------------------------
# Metrics: Exact AUROC, Matched-FAR Thresholding, TTD, Per-Fault Breakdown
# ---------------------------------------------------------------------------


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney AUROC in pure NumPy (no sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int32).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos_mask = y == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Average ranks for ties
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_r
        i = j
    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    u = rank_sum_pos - n_pos * (n_pos + 1) * 0.5
    return float(np.clip(u / (n_pos * n_neg), 0.0, 1.0))


def calibrate_threshold_for_far(
    healthy_scores: np.ndarray,
    target_far_pct: float = 1.0,
) -> float:
    """Select score threshold achieving target FAR (%) on healthy validation samples."""
    flat = np.asarray(healthy_scores, dtype=np.float64).ravel()
    q = float(np.clip(1.0 - target_far_pct / 100.0, 0.5, 0.9999))
    return float(np.quantile(flat, q))


def evaluate_detector_scores(
    scores_val: np.ndarray,
    ds_val: dict[str, Any],
    scores_test: np.ndarray,
    ds_test: dict[str, Any],
    *,
    target_far_pct: float = 1.0,
    fs_hz: float = DEFAULT_FS_HZ,
    warmup: int = WARMUP_STEPS,
    override_threshold: float | None = None,
) -> dict[str, Any]:
    """Compute fair FAR, MDR, F1, AUROC, TTD (median & p95), and per-fault metrics."""
    y_val = ds_val["labels"][:, warmup:]
    s_val = scores_val[:, warmup:]
    healthy_val = s_val[y_val < 0.5]
    thresh = (
        float(override_threshold)
        if override_threshold is not None
        else calibrate_threshold_for_far(healthy_val, target_far_pct=target_far_pct)
    )
    val_far_pct = float(100.0 * np.mean(healthy_val > thresh))

    y_te = ds_test["labels"][:, warmup:]
    s_te = scores_test[:, warmup:]
    pred_te = s_te > thresh

    healthy_mask = y_te < 0.5
    fault_mask = y_te >= 0.5

    fp = int(np.sum(pred_te & healthy_mask))
    tn = int(np.sum((~pred_te) & healthy_mask))
    tp = int(np.sum(pred_te & fault_mask))
    fn = int(np.sum((~pred_te) & fault_mask))

    far_pct = 100.0 * fp / max(fp + tn, 1)
    mdr_pct = 100.0 * fn / max(tp + fn, 1)
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    auroc = compute_auroc(y_te.astype(np.int32), s_te)

    # Event-level TTD [ms] and per-fault-class breakdown
    dt_ms = 1000.0 / fs_hz
    ttds_all: list[float] = []
    n_faulted = 0
    n_detected = 0
    per_cls: dict[str, dict[str, list[float] | int]] = {
        c: {"ttds": [], "n_faulted": 0, "n_detected": 0, "tp": 0, "fn": 0}
        for c in FAULT_CLASSES
    }

    for i, ftype in enumerate(ds_test["fault_types"]):
        t0 = int(ds_test["onset_indices"][i])
        if ftype == "healthy" or t0 < 0:
            continue
        n_faulted += 1
        bucket = per_cls[ftype]
        bucket["n_faulted"] = int(bucket["n_faulted"]) + 1
        post_pred = scores_test[i, t0:] > thresh
        tp_i = int(np.sum(post_pred))
        fn_i = int(len(post_pred) - tp_i)
        bucket["tp"] = int(bucket["tp"]) + tp_i
        bucket["fn"] = int(bucket["fn"]) + fn_i
        hits = np.flatnonzero(post_pred)
        if len(hits) > 0:
            ttd_ms = float(hits[0]) * dt_ms
            ttds_all.append(ttd_ms)
            n_detected += 1
            bucket["n_detected"] = int(bucket["n_detected"]) + 1
            bucket["ttds"].append(ttd_ms)  # type: ignore[union-attr]

    event_mdr_pct = 100.0 * (n_faulted - n_detected) / max(n_faulted, 1)
    ttd_med = float(np.median(ttds_all)) if ttds_all else None
    ttd_p95 = float(np.percentile(ttds_all, 95)) if ttds_all else None

    per_fault_out: dict[str, Any] = {}
    for c in FAULT_CLASSES:
        b = per_cls[c]
        nf = int(b["n_faulted"])
        nd = int(b["n_detected"])
        t_list: list[float] = b["ttds"]  # type: ignore[assignment]
        per_fault_out[c] = {
            "n_faulted": nf,
            "n_detected": nd,
            "mdr_pct": round(100.0 * int(b["fn"]) / max(int(b["tp"]) + int(b["fn"]), 1), 2),
            "event_mdr_pct": round(100.0 * (nf - nd) / max(nf, 1), 2),
            "ttd_median_ms": round(float(np.median(t_list)), 1) if t_list else None,
        }

    return {
        "threshold": round(thresh, 5),
        "val_far_pct": round(val_far_pct, 3),
        "far_pct": round(far_pct, 3),
        "mdr_pct": round(mdr_pct, 3),
        "event_mdr_pct": round(event_mdr_pct, 2),
        "f1": round(f1, 4),
        "auroc": round(auroc, 4),
        "ttd_median_ms": round(ttd_med, 1) if ttd_med is not None else None,
        "ttd_p95_ms": round(ttd_p95, 1) if ttd_p95 is not None else None,
        "n_detected": n_detected,
        "n_faulted": n_faulted,
        "per_fault_class": per_fault_out,
    }


# ---------------------------------------------------------------------------
# End-to-End Campaign Runner (Mock or Live ZUBoard 1CG Silicon + Optional GPU)
# ---------------------------------------------------------------------------


def _harvest_silicon_streams(
    *,
    host: str,
    port: int,
    n_total: int,
    seq_len: int,
    fs_hz: float,
    fs_hil_hz: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Harvest live ZUBoard 1CG 125 kHz DMA gyro residual streams safely."""
    from host.ftrt_silicon_autotuner import pause_hootl_cockpits, restore_postboot_1mhz_axes
    from host.gyro_dashboard import detect_ftrt_tier
    from host.run_lunar_gnc_mc_silicon import capture_live_silicon_gyro_residuals
    from host.zuboard_client import ZUBoardClient

    pause_hootl_cockpits((8990, 8991), paused=True)
    client: ZUBoardClient | None = None
    t0 = time.perf_counter()
    try:
        client = ZUBoardClient(host=host, port=port, timeout=1.5, mock=False)
        ver = int(client.reg_read(0xEC))
        st = int(client.reg_read(0xE4))
        tcn_st = int(client.reg_read(0xF4))
        tier_nib, ii_min, pl_clk_hz = detect_ftrt_tier(client)
        gyro_hw, cap_meta = capture_live_silicon_gyro_residuals(
            client,
            "stage1_v4_selfcal",
            n_runs=n_total,
            n_steps=seq_len,
            fs_hz=fs_hz,
            fs_hil_hz=fs_hil_hz,
        )
        wall_s = time.perf_counter() - t0
        sil_exp_s = float(n_total * seq_len) / fs_hz
        meta = {
            **cap_meta,
            "hw": {
                "version_hex": f"0x{ver:08X}",
                "status_hex": f"0x{st:08X}",
                "tcn_status_hex": f"0x{tcn_st:08X}",
                "tier_detected": tier_nib,
                "pl_clk_mhz": round(pl_clk_hz / 1e6, 3),
                "ii_min": ii_min,
            },
            "silicon_experience_s": round(sil_exp_s, 2),
            "harvest_wall_s": round(wall_s, 3),
            "ftrt_x": round(sil_exp_s / max(wall_s, 1e-6), 1),
        }
        return gyro_hw, meta
    finally:
        if client is not None:
            try:
                restore_postboot_1mhz_axes(client)
            finally:
                client.close()
        pause_hootl_cockpits((8990, 8991), paused=False)


def _select_representative_traces(
    ds_test: dict[str, Any],
    s_glrt: np.ndarray,
    s_f64: np.ndarray,
    s_hil: np.ndarray,
    m_glrt: dict[str, Any],
    m_f64: dict[str, Any],
    m_hil: dict[str, Any],
    fs_hz: float,
) -> list[dict[str, Any]]:
    """Pick 1 episode per fault class + 1 healthy thermal-stress episode for Plotly."""
    wanted = list(FAULT_CLASSES) + ["healthy"]
    traces: list[dict[str, Any]] = []
    for ftype in wanted:
        for i, ft in enumerate(ds_test["fault_types"]):
            if ft == ftype:
                seq_len = ds_test["labels"].shape[1]
                t_s = np.round(np.arange(seq_len, dtype=np.float64) / fs_hz, 3).tolist()
                traces.append(
                    {
                        "fault_type": ftype,
                        "seed": int(ds_test["seeds"][i]),
                        "fault_onset_idx": int(ds_test["onset_indices"][i]),
                        "t_s": t_s,
                        "gx_res_dps": np.round(ds_test["gyro_dps"][i, :, 0], 4).tolist(),
                        "gy_res_dps": np.round(ds_test["gyro_dps"][i, :, 1], 4).tolist(),
                        "gz_res_dps": np.round(ds_test["gyro_dps"][i, :, 2], 4).tolist(),
                        "dT_degC": np.round(ds_test["dT_degC"][i], 3).tolist(),
                        "label": [int(v) for v in ds_test["labels"][i]],
                        "glrt_score": np.round(s_glrt[i], 3).tolist(),
                        "glrt_thresh": m_glrt["threshold"],
                        "float64_tcn_score": np.round(s_f64[i], 4).tolist(),
                        "float64_tcn_prob": np.round(1.0 / (1.0 + np.exp(-np.clip(s_f64[i], -40.0, 40.0))), 4).tolist(),
                        "float64_tcn_thresh": m_f64["threshold"],
                        "silicon_tcn_score": np.round(s_hil[i], 4).tolist(),
                        "silicon_tcn_prob": np.round(1.0 / (1.0 + np.exp(-np.clip(s_hil[i], -40.0, 40.0))), 4).tolist(),
                        "silicon_tcn_thresh": m_hil["threshold"],
                    }
                )
                break
    return traces


def run_hil_neural_fdi_campaign(
    *,
    mock: bool = True,
    train_gpu: bool = False,
    host: str = "192.168.1.10",
    port: int = 5000,
    n_train: int = 64,
    n_val: int = 24,
    n_test: int = 36,
    seq_len: int = 200,
    fs_hz: float = DEFAULT_FS_HZ,
    fs_hil_hz: float = 125_000.0,
    epochs: int | None = None,
    seed: int = 20261221,
    target_far_pct: float = 1.0,
) -> dict[str, Any]:
    """Run full 3-way HIL Neural FDI benchmark and return structured JSON receipt."""
    t_all0 = time.perf_counter()

    # Strictly disjoint seed blocks across train / val / test
    train_seeds = [seed + i for i in range(n_train)]
    val_seeds = [seed + 10_000 + i for i in range(n_val)]
    test_seeds = [seed + 20_000 + i for i in range(n_test)]
    ideal_train_seeds = [seed + 30_000 + i for i in range(n_train)]
    ideal_val_seeds = [seed + 40_000 + i for i in range(n_val)]

    assert set(train_seeds).isdisjoint(val_seeds)
    assert set(train_seeds).isdisjoint(test_seeds)
    assert set(val_seeds).isdisjoint(test_seeds)

    # 1. Harvest silicon (or mock-silicon) residual streams
    n_total = n_train + n_val + n_test
    if mock:
        t_h0 = time.perf_counter()
        gyro_sil_all, dT_sil_all = generate_mock_silicon_streams(
            train_seeds + val_seeds + test_seeds, seq_len, fs_hz=fs_hz
        )
        harvest_wall_s = time.perf_counter() - t_h0
        sil_exp_s = float(n_total * seq_len) / fs_hz
        cap_meta: dict[str, Any] = {
            "source": "mock_calibrated_fixed_point_silicon",
            "frames_captured": 0,
            "silicon_experience_s": round(sil_exp_s, 2),
            "harvest_wall_s": round(harvest_wall_s, 3),
            "ftrt_x": round(sil_exp_s / max(harvest_wall_s, 1e-6), 1),
        }
        provenance = "simulated"
    else:
        gyro_hw_all, cap_meta = _harvest_silicon_streams(
            host=host,
            port=port,
            n_total=n_total,
            seq_len=seq_len,
            fs_hz=fs_hz,
            fs_hil_hz=fs_hil_hz,
        )
        harvest_wall_s = float(cap_meta["harvest_wall_s"])
        dT_sil_all = np.zeros((n_total, seq_len), dtype=np.float64)
        for idx, s in enumerate(train_seeds + val_seeds + test_seeds):
            dT_sil_all[idx] = _generate_thermal_profile(seq_len, np.random.default_rng(int(s) + 55_000), aggressive=True)
        gyro_sil_all = apply_mission_thermal_hysteresis_to_silicon(
            gyro_hw_all, dT_sil_all, train_seeds + val_seeds + test_seeds
        )
        provenance = "measured"

    # Split strictly disjoint train / val / test captures
    gyro_tr_sil = gyro_sil_all[:n_train]
    dT_tr_sil = dT_sil_all[:n_train]
    gyro_va_sil = gyro_sil_all[n_train : n_train + n_val]
    dT_va_sil = dT_sil_all[n_train : n_train + n_val]
    gyro_te_sil = gyro_sil_all[n_train + n_val :]
    dT_te_sil = dT_sil_all[n_train + n_val :]

    ds_tr_hil = build_labeled_fdi_dataset(gyro_tr_sil, dT_tr_sil, train_seeds, fs_hz=fs_hz, mode_tag="silicon")
    ds_va_sil = build_labeled_fdi_dataset(gyro_va_sil, dT_va_sil, val_seeds, fs_hz=fs_hz, mode_tag="silicon")
    ds_te_sil = build_labeled_fdi_dataset(gyro_te_sil, dT_te_sil, test_seeds, fs_hz=fs_hz, mode_tag="silicon")

    # Idealized float64 dataset for Baseline B (Sim-to-Silicon Gap)
    gyro_tr_id, dT_tr_id = generate_ideal_float64_streams(ideal_train_seeds, seq_len, fs_hz=fs_hz)
    gyro_va_id, dT_va_id = generate_ideal_float64_streams(ideal_val_seeds, seq_len, fs_hz=fs_hz)
    ds_tr_f64 = build_labeled_fdi_dataset(gyro_tr_id, dT_tr_id, ideal_train_seeds, fs_hz=fs_hz, mode_tag="ideal")
    ds_va_f64 = build_labeled_fdi_dataset(gyro_va_id, dT_va_id, ideal_val_seeds, fs_hz=fs_hz, mode_tag="ideal")

    # 2. Baseline A: Classical GLRT / Mahalanobis chi^2 detector (fit on healthy train)
    t_g0 = time.perf_counter()
    healthy_idx_tr = [i for i, ft in enumerate(ds_tr_hil["fault_types"]) if ft == "healthy"]
    glrt = SlidingWindowGLRT(window=12, shrinkage=0.05).fit(ds_tr_hil["gyro_dps"][healthy_idx_tr])
    glrt_train_s = time.perf_counter() - t_g0

    t_gi0 = time.perf_counter()
    s_va_glrt = glrt.score_batch(ds_va_sil["gyro_dps"])
    s_te_glrt = glrt.score_batch(ds_te_sil["gyro_dps"])
    glrt_infer_s = time.perf_counter() - t_gi0

    m_glrt = evaluate_detector_scores(
        s_va_glrt, ds_va_sil, s_te_glrt, ds_te_sil, target_far_pct=target_far_pct, fs_hz=fs_hz
    )

    # 2b. Baseline A2: Temperature-regressed 4-channel GLRT ([gx, gy, gz, dT] + dT_dot)
    t_g4_0 = time.perf_counter()
    glrt_4ch = TempRegressedGLRT(window=12, shrinkage=0.05).fit(
        ds_tr_hil["gyro_dps"][healthy_idx_tr], ds_tr_hil["dT_degC"][healthy_idx_tr]
    )
    glrt4_train_s = time.perf_counter() - t_g4_0

    t_g4i0 = time.perf_counter()
    s_va_glrt4 = glrt_4ch.score_batch(ds_va_sil["gyro_dps"], ds_va_sil["dT_degC"])
    s_te_glrt4 = glrt_4ch.score_batch(ds_te_sil["gyro_dps"], ds_te_sil["dT_degC"])
    glrt4_infer_s = time.perf_counter() - t_g4i0

    m_glrt4 = evaluate_detector_scores(
        s_va_glrt4, ds_va_sil, s_te_glrt4, ds_te_sil, target_far_pct=target_far_pct, fs_hz=fs_hz
    )

    # 3. Train Baseline B (Float64-Trained TCN) and Proposed (Direct Silicon-Trained HIL TCN)
    use_pytorch = torch is not None and (train_gpu or (not mock))
    if use_pytorch:
        n_ep = int(epochs) if epochs is not None else 150
        w_f64, b_f64, tr_meta_f64 = train_fdi_tcn_pytorch(
            ds_tr_f64["x_q8"], ds_tr_f64["labels"], epochs=n_ep, seed=seed + 101, use_gpu=train_gpu
        )
        w_hil, b_hil, tr_meta_hil = train_fdi_tcn_pytorch(
            ds_tr_hil["x_q8"], ds_tr_hil["labels"], epochs=n_ep, seed=seed + 202, use_gpu=train_gpu
        )
    else:
        n_ep = int(epochs) if epochs is not None else 100
        w_f64, b_f64, tr_meta_f64 = train_fdi_tcn_numpy(
            ds_tr_f64["x_q8"], ds_tr_f64["labels"], epochs=n_ep, seed=seed + 101
        )
        w_hil, b_hil, tr_meta_hil = train_fdi_tcn_numpy(
            ds_tr_hil["x_q8"], ds_tr_hil["labels"], epochs=n_ep, seed=seed + 202
        )

    # 4. Bit-exact INT8 inference & parity/causality verification (pure NumPy!)
    # Use raw Q7.8 float logits (logits_q8 / 256.0) for ranking, AUROC, and thresholding
    # so heavy-tail glitches never cause sigmoid saturation collapse at threshold == 1.0.
    t_f0 = time.perf_counter()
    logits_va_f64_id = int8_fdi_forward_numpy(ds_va_f64["x_q8"], w_f64, b_f64)
    logits_va_f64 = int8_fdi_forward_numpy(ds_va_sil["x_q8"], w_f64, b_f64)
    logits_te_f64 = int8_fdi_forward_numpy(ds_te_sil["x_q8"], w_f64, b_f64)
    f64_infer_s = time.perf_counter() - t_f0

    t_h_inf0 = time.perf_counter()
    logits_va_hil = int8_fdi_forward_numpy(ds_va_sil["x_q8"], w_hil, b_hil)
    logits_te_hil = int8_fdi_forward_numpy(ds_te_sil["x_q8"], w_hil, b_hil)
    hil_infer_s = time.perf_counter() - t_h_inf0

    s_va_f64_id = logits_va_f64_id.astype(np.float64) / ACT_SCALE
    s_va_f64 = logits_va_f64.astype(np.float64) / ACT_SCALE
    s_te_f64 = logits_te_f64.astype(np.float64) / ACT_SCALE
    s_va_hil = logits_va_hil.astype(np.float64) / ACT_SCALE
    s_te_hil = logits_te_hil.astype(np.float64) / ACT_SCALE

    m_f64 = evaluate_detector_scores(
        s_va_f64, ds_va_sil, s_te_f64, ds_te_sil, target_far_pct=target_far_pct, fs_hz=fs_hz
    )
    # Also report what happens if Baseline B uses its naive float64-val threshold directly on silicon!
    naive_f64_thr = calibrate_threshold_for_far(
        s_va_f64_id[:, WARMUP_STEPS:][ds_va_f64["labels"][:, WARMUP_STEPS:] < 0.5],
        target_far_pct=target_far_pct,
    )
    naive_te_healthy = s_te_f64[:, WARMUP_STEPS:][ds_te_sil["labels"][:, WARMUP_STEPS:] < 0.5]
    m_f64["float64_val_threshold"] = round(naive_f64_thr, 5)
    m_f64["float64_val_threshold_test_far_pct"] = round(float(100.0 * np.mean(naive_te_healthy > naive_f64_thr)), 3)

    m_hil = evaluate_detector_scores(
        s_va_hil, ds_va_sil, s_te_hil, ds_te_sil, target_far_pct=target_far_pct, fs_hz=fs_hz
    )

    # 5. Formal oracle checks: 0-LSB INT8 parity & strict causality
    parity_f64 = verify_int8_parity_numpy(ds_te_sil["x_q8"], w_f64, b_f64, n_check_seqs=3)
    parity_hil = verify_int8_parity_numpy(ds_te_sil["x_q8"], w_hil, b_hil, n_check_seqs=3)
    causality = verify_strict_causality(w_hil, b_hil, seq_len=min(seq_len, 128), cut_idx=min(seq_len // 2, 64), seed=seed)

    n_infer_steps_val_test = float((n_val + n_test) * seq_len)

    def _pack_method(
        label: str,
        metrics: dict[str, Any],
        *,
        max_lsb_diff: int | None,
        macs: int,
        params: int,
        w_bytes: int,
        h_wall: float,
        t_wall: float,
        i_wall: float,
        n_steps_i: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        out = {
            "label": label,
            **metrics,
            "max_lsb_diff": max_lsb_diff,
            "macs_per_inference": macs,
            "param_count": params,
            "weight_rom_bytes": w_bytes,
            "harvest_wall_s": round(h_wall, 3),
            "train_wall_s": round(t_wall, 3),
            "infer_wall_s": round(i_wall, 4),
            "infer_us_per_step": round(1e6 * i_wall / max(n_steps_i, 1.0), 2),
        }
        if extra:
            out.update(extra)
        return out

    traces = _select_representative_traces(
        ds_te_sil, s_te_glrt, s_te_f64, s_te_hil, m_glrt, m_f64, m_hil, fs_hz
    )

    total_wall_s = time.perf_counter() - t_all0
    receipt: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": "T4_direct_hil_neural_fdi",
        "provenance": provenance,
        "command": " ".join(sys.argv),
        "git_sha": _git_short_sha(),
        "seed": int(seed),
        "train_seeds": train_seeds,
        "val_seeds": val_seeds,
        "test_seeds": test_seeds,
        "ideal_train_seeds": ideal_train_seeds,
        "ideal_val_seeds": ideal_val_seeds,
        "dataset": {
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "seq_len": seq_len,
            "warmup_steps": WARMUP_STEPS,
            "fs_hz": fs_hz,
            "target_far_pct": target_far_pct,
            "fault_classes": list(FAULT_CLASSES),
        },
        "architecture": {
            "name": "CausalDilatedFdiTCN",
            "c_in": C_IN,
            "c_hid": C_HID,
            "k_sz": K_SZ,
            "dilations": list(DILATIONS),
            "receptive_field_steps": RECEPTIVE_FIELD,
            "macs_per_inference": TOTAL_WEIGHTS,
            "param_count": TOTAL_PARAMS,
            "weight_rom_bytes": WEIGHT_ROM_BYTES,
            "bias_rom_bytes": BIAS_ROM_BYTES,
            "total_rom_bytes": TOTAL_ROM_BYTES,
            "features": list(FEATURE_NAMES),
            "feature_scales": [float(v) for v in FEATURE_SCALES],
            "quantization": "INT8 Q1.6 weights, INT16 Q7.8 activations, INT32 Q14 biases, (acc+32)>>6",
        },
        "trainer_backend": tr_meta_hil["backend"],
        "trainer_device": tr_meta_hil["device"],
        "hardware_capture": cap_meta,
        "causality_check": causality,
        "parity_check": {
            "float64_tcn_int8": parity_f64,
            "silicon_hil_tcn_int8": parity_hil,
            "max_lsb_diff": max(parity_f64["max_lsb_diff"], parity_hil["max_lsb_diff"]),
        },
        "methods": {
            "classical_glrt": _pack_method(
                "Baseline A: Classical GLRT (3-ch Sliding-Window chi^2)",
                m_glrt,
                max_lsb_diff=None,
                macs=30,
                params=12,
                w_bytes=96,
                h_wall=harvest_wall_s,
                t_wall=glrt_train_s,
                i_wall=glrt_infer_s,
                n_steps_i=n_infer_steps_val_test,
            ),
            "glrt_4ch_temp_regressed": _pack_method(
                "Baseline A2: Temp-Regressed 4-ch GLRT ([gx,gy,gz,dT] + dT_dot)",
                m_glrt4,
                max_lsb_diff=None,
                macs=42,
                params=21,
                w_bytes=168,
                h_wall=harvest_wall_s,
                t_wall=glrt4_train_s,
                i_wall=glrt4_infer_s,
                n_steps_i=n_infer_steps_val_test,
            ),
            "float64_tcn_int8": _pack_method(
                "Baseline B: Float64-Trained TCN -> INT8 (Sim-to-Silicon Gap)",
                m_f64,
                max_lsb_diff=parity_f64["max_lsb_diff"],
                macs=TOTAL_WEIGHTS,
                params=TOTAL_PARAMS,
                w_bytes=WEIGHT_ROM_BYTES,
                h_wall=0.0,
                t_wall=float(tr_meta_f64["train_wall_s"]),
                i_wall=f64_infer_s,
                n_steps_i=float((2 * n_val + n_test) * seq_len),
                extra={"train_meta": tr_meta_f64},
            ),
            "silicon_hil_tcn_int8": _pack_method(
                "Proposed: Direct HIL Silicon-Trained TCN (INT8 QAT)",
                m_hil,
                max_lsb_diff=parity_hil["max_lsb_diff"],
                macs=TOTAL_WEIGHTS,
                params=TOTAL_PARAMS,
                w_bytes=WEIGHT_ROM_BYTES,
                h_wall=harvest_wall_s,
                t_wall=float(tr_meta_hil["train_wall_s"]),
                i_wall=hil_infer_s,
                n_steps_i=n_infer_steps_val_test,
                extra={"train_meta": tr_meta_hil},
            ),
        },
        "representative_traces": traces,
        "timing": {
            "harvest_wall_s": round(harvest_wall_s, 3),
            "train_f64_wall_s": round(float(tr_meta_f64["train_wall_s"]), 3),
            "train_hil_wall_s": round(float(tr_meta_hil["train_wall_s"]), 3),
            "total_wall_s": round(total_wall_s, 3),
        },
    }
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="T4: Direct HIL Neural FDI Training (Zero Sim-to-Silicon Gap)")
    ap.add_argument("--mock", action="store_true", help="Run offline with fixed-point mock-silicon streams (no board)")
    ap.add_argument("--silicon", action="store_true", help="Harvest live ZUBoard 1CG 125 kHz DMA residual streams")
    ap.add_argument("--train-gpu", action="store_true", help="Train with PyTorch STE-QAT on CUDA GPU when available")
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--target-far-pct", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    use_mock = bool(args.mock or not args.silicon)
    if use_mock:
        n_train = args.n_train if args.n_train is not None else 128
        n_val = args.n_val if args.n_val is not None else 36
        n_test = args.n_test if args.n_test is not None else 48
        seq_len = args.seq_len if args.seq_len is not None else 200
    else:
        # Harvest ~600+ s of genuine ZUBoard 1CG silicon experience at ~154x RT in a few seconds
        n_train = args.n_train if args.n_train is not None else 140
        n_val = args.n_val if args.n_val is not None else 48
        n_test = args.n_test if args.n_test is not None else 64
        seq_len = args.seq_len if args.seq_len is not None else 240

    res = run_hil_neural_fdi_campaign(
        mock=use_mock,
        train_gpu=bool(args.train_gpu),
        host=args.host,
        port=args.port,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        seq_len=seq_len,
        epochs=args.epochs,
        seed=args.seed,
        target_far_pct=args.target_far_pct,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(
        f"=== T4 Direct HIL Neural FDI ({res['provenance']}, backend={res['trainer_backend']}, "
        f"total={res['timing']['total_wall_s']:.2f}s) ==="
    )
    print(
        f"  Causality pass={res['causality_check']['pass']} | "
        f"INT8 max_lsb_diff={res['parity_check']['max_lsb_diff']} | "
        f"Arch={res['architecture']['macs_per_inference']} MACs, {res['architecture']['weight_rom_bytes']} B"
    )
    for key in ("classical_glrt", "glrt_4ch_temp_regressed", "float64_tcn_int8", "silicon_hil_tcn_int8"):
        m = res["methods"][key]
        print(
            f"  [{key:20s}] FAR={m['far_pct']:5.2f}% | MDR={m['mdr_pct']:5.2f}% "
            f"(ev={m['event_mdr_pct']:5.1f}%) | F1={m['f1']:.3f} | AUROC={m['auroc']:.3f} | "
            f"TTD={m['ttd_median_ms']}ms (p95={m['ttd_p95_ms']}ms)"
        )
    print(f"Saved receipt -> {args.out}")


if __name__ == "__main__":
    main()
