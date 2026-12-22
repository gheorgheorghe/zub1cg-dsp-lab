#!/usr/bin/env python3
"""Train & Export Strictly-Causal AI-IMU 1D-CNN to Bare-Metal Cortex-R5F INT8/Q6.10 C Header.

Why native causal training matters:
  `04_ai_imu_adaptive_eskf.py` trained with centered zero-padding (`padding = d*(k-1)//2`),
  whose `h[:, :, -8:]` recent-slice pooling relies on the right-edge zero boundary.
  Naive weight transfer to a streaming causal ring buffer breaks under high vibration.
  This script trains the EXACT strictly-causal dilated Conv1d architecture matching
  `sw/r5f_realtime/src/ai_imu_cnn.c` (left-only replicate/causal lag = (k-1)*d, zero
  right-edge lookahead), folds Conv1d + BatchNorm1d algebraically, and exports per-channel
  symmetric INT8 weights + uint32 Q22 multipliers + Q6.10 biases + 513-entry SiLU LUT.

Output:
  model/ai_imu_causal_r5f.pt                 (reproducible PyTorch checkpoint)
  sw/r5f_realtime/src/ai_imu_cnn_weights.h   (81.09 KB INT8 weights + SiLU LUT)
"""

from __future__ import annotations

import argparse
from importlib.machinery import SourceFileLoader
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_04 = Path("/gemini/gpu-dsp-ml-lab/04_ai_imu_adaptive_eskf.py")
CAUSAL_CKPT = REPO_ROOT / "model" / "ai_imu_causal_r5f.pt"
OUT_HEADER = REPO_ROOT / "sw" / "r5f_realtime" / "src" / "ai_imu_cnn_weights.h"
OUT_NPZ = REPO_ROOT / "host" / "hootl" / "ai_imu_causal_weights.npz"

ACT_FRAC = 10
ACT_SCALE = 1 << ACT_FRAC  # 1024 (Q6.10)
RSHIFT = 22
SILU_MIN_Q = -16384  # -16.0
SILU_MAX_Q = 16384   # +16.0
SILU_STEP_SHIFT = 6  # step = 64 LSB (0.0625)
SILU_LUT_LEN = ((SILU_MAX_Q - SILU_MIN_Q) >> SILU_STEP_SHIFT) + 1  # 513


class CausalConv1d(nn.Module):
    """Left-only causal Conv1d matching `ai_imu_cnn.c` circular ring buffers exactly."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0), mode="replicate")
        return self.conv(x)


class CausalAIIMUAdapterNet(nn.Module):
    """Strictly-causal streaming 1D-CNN (100% isomorphic to `ai_imu_cnn.c`)."""

    def __init__(self, in_ch: int = 8, hidden: int = 48):
        super().__init__()
        self.c1 = CausalConv1d(in_ch, hidden, kernel_size=5, dilation=1)
        self.b1 = nn.BatchNorm1d(hidden)
        self.c2 = CausalConv1d(hidden, hidden, kernel_size=5, dilation=2)
        self.b2 = nn.BatchNorm1d(hidden)
        self.c3 = CausalConv1d(hidden, hidden * 2, kernel_size=3, dilation=4)
        self.b3 = nn.BatchNorm1d(hidden * 2)
        self.c4 = CausalConv1d(hidden * 2, hidden * 2, kernel_size=3, dilation=2)
        self.b4 = nn.BatchNorm1d(hidden * 2)
        self.h1 = nn.Linear(hidden * 6, hidden * 2)
        self.h2 = nn.Linear(hidden * 2, 5)

    def forward_seq(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Run full trajectory sequence (B, 8, T) strictly causally -> (B, 96, T)."""
        h = F.silu(self.b1(self.c1(x_seq)))
        h = F.silu(self.b2(self.c2(h)))
        h = F.silu(self.b3(self.c3(h)))
        h = F.silu(self.b4(self.c4(h)))
        return h

    def forward_head_at(self, h_seq: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Evaluate 64-sample rolling Avg + Max + Last-8 pooling + MLP head at `indices`."""
        # h_seq: (B, 96, T); pad left by 63 replicate frames so index 0 matches cold-start ring fill
        h_pad = F.pad(h_seq, (63, 0), mode="replicate")
        # Gather (B, 96, M, 64)
        B, C, _ = h_pad.shape
        offs = torch.arange(64, device=h_seq.device)[None, :]  # (1, 64)
        idx = indices[:, None] + offs                          # (M, 64)
        # h_win: (B, M, C, 64)
        h_win = h_pad[:, :, idx].permute(0, 2, 1, 3)
        h_avg = h_win.mean(dim=-1)
        h_max = h_win.amax(dim=-1)
        h_rec = h_win[:, :, :, -8:].mean(dim=-1)
        feat = torch.cat([h_avg, h_max, h_rec], dim=-1)        # (B, M, 288)
        hid = F.silu(self.h1(feat))
        return self.h2(hid)                                    # (B, M, 5)


def traj_to_seq_features(a_meas: np.ndarray, w_meas: np.ndarray) -> np.ndarray:
    """(T, 3) -> (8, T) float32 matching ai_imu_cnn_pack_features_q10()."""
    a_norm = np.linalg.norm(a_meas, axis=1, keepdims=True)
    w_norm = np.linalg.norm(w_meas, axis=1, keepdims=True)
    feat = np.concatenate([
        a_meas[:, 0:1] / 10.0,
        a_meas[:, 1:2] / 10.0,
        (a_meas[:, 2:3] - 9.80665) / 10.0,
        w_meas,
        (a_norm - 9.80665) / 10.0,
        w_norm,
    ], axis=1).T.astype(np.float32)
    return feat


def train_causal_model(epochs: int = 36, n_train: int = 96, n_val: int = 16) -> CausalAIIMUAdapterNet:
    mod = SourceFileLoader("m04", str(SRC_04)).load_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training strictly-causal CausalAIIMUAdapterNet on {device} ({n_train} train / {n_val} val trajectories, {epochs} epochs)...")
    t0 = time.perf_counter()

    def build_split(n_traj: int, seed_base: int):
        xs, ys = [], []
        stride = 5
        idx = np.arange(0, mod.N_STEPS, stride)
        for i in range(n_traj):
            tr = mod.simulate_3d_trajectory(np.random.default_rng(seed_base + i))
            xs.append(traj_to_seq_features(tr["a_meas"], tr["w_meas"]))
            y = np.stack([
                np.log(np.clip(tr["q_acc_mult"][idx], 1.0, 49.4)),
                np.log(np.clip(tr["q_gyr_mult"][idx], 1.0, 49.4)),
                np.log(np.clip(tr["r_nhc_mult"][idx], 1.0, 60.3)),
                np.log(np.clip(tr["r_grav_mult"][idx], 1.0, 73.7)),
                tr["zupt_true"][idx].astype(np.float32),
            ], axis=-1).astype(np.float32)
            ys.append(y)
        return (
            torch.from_numpy(np.stack(xs, axis=0)).to(device),
            torch.from_numpy(np.stack(ys, axis=0)).to(device),
            torch.from_numpy(idx).long().to(device),
        )

    x_tr, y_tr, idx_t = build_split(n_train, 1000)
    x_va, y_va, _ = build_split(n_val, 5000)

    model = CausalAIIMUAdapterNet(in_ch=8, hidden=48).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = 1e9
    best_sd = None
    batch_sz = 12
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for b0 in range(0, n_train, batch_sz):
            bi = perm[b0 : b0 + batch_sz]
            opt.zero_grad(set_to_none=True)
            h = model.forward_seq(x_tr[bi])
            pred = model.forward_head_at(h, idx_t)
            loss_reg = F.smooth_l1_loss(pred[:, :, :4], y_tr[bi, :, :4], beta=0.25)
            loss_zupt = F.binary_cross_entropy_with_logits(pred[:, :, 4], y_tr[bi, :, 4])
            loss = loss_reg + 0.6 * loss_zupt
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            h_v = model.forward_seq(x_va)
            p_v = model.forward_head_at(h_v, idx_t)
            vl = float(
                F.smooth_l1_loss(p_v[:, :, :4], y_va[:, :, :4], beta=0.25)
                + 0.6 * F.binary_cross_entropy_with_logits(p_v[:, :, 4], y_va[:, :, 4])
            )
            if vl < best_val:
                best_val = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.cpu().eval()
    dt_s = time.perf_counter() - t0
    print(f"Trained CausalAIIMUAdapterNet in {dt_s:.2f} s | best val loss = {best_val:.4f}")
    torch.save({"model_state_dict": best_sd, "best_val_loss": best_val, "in_ch": 8, "hidden": 48}, CAUSAL_CKPT)
    return model


def fold_conv_bn(
    w_conv: np.ndarray,
    b_conv: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    inv_std = gamma / np.sqrt(var + eps)
    w_fold = w_conv * inv_std[:, None, None]
    b_fold = (b_conv - mean) * inv_std + beta
    return w_fold.astype(np.float64), b_fold.astype(np.float64)


def quantize_per_channel(w: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    co = w.shape[0]
    w_flat = w.reshape(co, -1)
    max_abs = np.max(np.abs(w_flat), axis=1)
    scale = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0 / 127.0)
    w_q = np.clip(np.rint(w / scale.reshape((co,) + (1,) * (w.ndim - 1))), -127, 127).astype(np.int8)
    mult_f = scale * float(1 << RSHIFT)
    mult_u32 = np.clip(np.rint(mult_f), 1, 2**31 - 1).astype(np.uint32)
    b_q10 = np.clip(np.rint(b * ACT_SCALE), -2**30, 2**30 - 1).astype(np.int32)
    return w_q, mult_u32, b_q10


def build_silu_lut() -> np.ndarray:
    lut = np.zeros(SILU_LUT_LEN, dtype=np.int16)
    for i in range(SILU_LUT_LEN):
        q = SILU_MIN_Q + (i << SILU_STEP_SHIFT)
        x = q / float(ACT_SCALE)
        y = x / (1.0 + math.exp(-x)) if x >= -30.0 else 0.0
        lut[i] = int(np.clip(np.rint(y * ACT_SCALE), -32768, 32767))
    return lut


def fmt_array(ctype: str, name: str, arr: np.ndarray, per_line: int = 16) -> str:
    flat = arr.ravel()
    lines = [f"static const {ctype} {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(str(int(x)) for x in flat[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def export_header(sd: dict[str, torch.Tensor]) -> None:
    conv_specs = [
        ("c1", "c1.conv", "b1", 1),
        ("c2", "c2.conv", "b2", 2),
        ("c3", "c3.conv", "b3", 4),
        ("c4", "c4.conv", "b4", 2),
    ]
    parts = [
        "#ifndef AI_IMU_CNN_WEIGHTS_H",
        "#define AI_IMU_CNN_WEIGHTS_H",
        "",
        "/* Auto-generated by model/export_ai_imu_r5f.py from native strictly-causal AI-IMU 1D-CNN */",
        "/* BN-folded symmetric INT8 weights, Q22 uint32 multipliers, Q6.10 biases */",
        "",
        "#include <stdint.h>",
        "",
    ]
    total_w_bytes = 0
    for tag, ck, bk, dil in conv_specs:
        wf, bf = fold_conv_bn(
            sd[f"{ck}.weight"].numpy(),
            sd[f"{ck}.bias"].numpy(),
            sd[f"{bk}.weight"].numpy(),
            sd[f"{bk}.bias"].numpy(),
            sd[f"{bk}.running_mean"].numpy(),
            sd[f"{bk}.running_var"].numpy(),
        )
        wf_omc = np.transpose(wf, (0, 2, 1))  # (Co, K, Ci)
        wq, mq, bq = quantize_per_channel(wf_omc, bf)
        total_w_bytes += wq.size
        parts.append(f"/* Layer {tag}: shape (Co={wf.shape[0]}, K={wf.shape[2]}, Ci={wf.shape[1]}), causal dilation={dil} */")
        parts.append(fmt_array("int8_t", f"ai_imu_{tag}_w", wq))
        parts.append(fmt_array("uint32_t", f"ai_imu_{tag}_mult", mq))
        parts.append(fmt_array("int32_t", f"ai_imu_{tag}_b", bq))
        parts.append("")

    for tag, lk in [("h1", "h1"), ("h2", "h2")]:
        wf = sd[f"{lk}.weight"].numpy().astype(np.float64)
        bf = sd[f"{lk}.bias"].numpy().astype(np.float64)
        wq, mq, bq = quantize_per_channel(wf, bf)
        total_w_bytes += wq.size
        parts.append(f"/* Head {tag}: shape (Co={wf.shape[0]}, Ci={wf.shape[1]}) */")
        parts.append(fmt_array("int8_t", f"ai_imu_{tag}_w", wq))
        parts.append(fmt_array("uint32_t", f"ai_imu_{tag}_mult", mq))
        parts.append(fmt_array("int32_t", f"ai_imu_{tag}_b", bq))
        parts.append("")

    silu_lut = build_silu_lut()
    parts.append("/* 513-entry piecewise-linear SiLU LUT over Q6.10 [-16.0, +16.0] */")
    parts.append(fmt_array("int16_t", "ai_imu_silu_lut", silu_lut))
    parts.append("")
    parts.append("#endif /* AI_IMU_CNN_WEIGHTS_H */")
    parts.append("")
    OUT_HEADER.write_text("\n".join(parts))
    print(f"Exported {OUT_HEADER} ({total_w_bytes:,} INT8 weight bytes = {total_w_bytes/1024.0:.2f} KB)")


def export_numpy_npz(sd: dict[str, torch.Tensor], out_path: Path = OUT_NPZ) -> None:
    """Export BN-folded float16 weights + float32 biases for pure-NumPy host inference (zero PyTorch runtime dep)."""
    arrays: dict[str, np.ndarray] = {}
    total_params = 0
    for tag, ck, bk in [
        ("c1", "c1.conv", "b1"),
        ("c2", "c2.conv", "b2"),
        ("c3", "c3.conv", "b3"),
        ("c4", "c4.conv", "b4"),
    ]:
        wf, bf = fold_conv_bn(
            sd[f"{ck}.weight"].numpy(),
            sd[f"{ck}.bias"].numpy(),
            sd[f"{bk}.weight"].numpy(),
            sd[f"{bk}.bias"].numpy(),
            sd[f"{bk}.running_mean"].numpy(),
            sd[f"{bk}.running_var"].numpy(),
        )
        wf_okc = np.transpose(wf, (0, 2, 1)).astype(np.float32)  # (Co, K, Ci)
        arrays[f"{tag}_w"] = wf_okc.astype(np.float16)
        arrays[f"{tag}_b"] = bf.astype(np.float32)
        total_params += wf_okc.size + bf.size
    for tag in ("h1", "h2"):
        wf = sd[f"{tag}.weight"].numpy().astype(np.float32)
        bf = sd[f"{tag}.bias"].numpy().astype(np.float32)
        arrays[f"{tag}_w"] = wf.astype(np.float16)
        arrays[f"{tag}_b"] = bf.astype(np.float32)
        total_params += wf.size + bf.size
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"Exported {out_path} ({total_params:,} BN-folded params, {out_path.stat().st_size / 1024.0:.2f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="Force retraining even if causal checkpoint exists")
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--npz-only", action="store_true", help="Only export pure-NumPy host/hootl/ai_imu_causal_weights.npz")
    args = ap.parse_args()

    if args.retrain or not CAUSAL_CKPT.is_file():
        model = train_causal_model(epochs=args.epochs)
        sd = model.state_dict()
    else:
        ckpt = torch.load(CAUSAL_CKPT, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"]
        print(f"Loaded existing causal checkpoint {CAUSAL_CKPT} (val_loss={ckpt['best_val_loss']:.4f})")
    if not args.npz_only:
        export_header(sd)
    export_numpy_npz(sd)


if __name__ == "__main__":
    main()
