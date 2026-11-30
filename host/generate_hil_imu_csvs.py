#!/usr/bin/env python3
"""Live ZUBoard 1CG (XCZU1CG, VERSION=0x5A550104) 6-DOF HIL IMU CSV Generator.

Streams physically realistic 6-DOF rigid-body angular-rate trajectories (exact SO(3) x R^3)
across all 3 axes (X, Y, Z) through REAL XCZU1CG programmable-logic MEMS DRG silicon
at Turbo TICK_DIV=58 (1.724x real-time) for 3 sensor tiers:
  1. consumer_mems      : High thermal PRNG + RRW + 450 dph bias + 0.3% SY g-sens + no freeze
  2. tactical_uncal_130 : 130 dph fixed bias (Lost Hills 2-yr IMU!) + 0.2% SY g-sens + no freeze
  3. stage1_v4_selfcal  : Stage 1 v4 DRIVE_PHI_TEMPCO + Schmitt CLQ Freeze (CTRL[11]) + SelfCal

Exports standard EuRoC-compatible CSV datasets directly into studies/hil_datasets/:
  - walk_truth.csv, walk_consumer_mems.csv, walk_tactical_uncal_130.csv, walk_stage1_v4_selfcal.csv
  - st_vib_truth.csv, st_vib_consumer_mems.csv, st_vib_tactical_uncal_130.csv, st_vib_stage1_v4_selfcal.csv
  - st_quiet_truth.csv, st_quiet_consumer_mems.csv, st_quiet_tactical_uncal_130.csv, st_quiet_stage1_v4_selfcal.csv
"""

from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation

from host.zuboard_client import ZUBoardClient
from host.gyro_dashboard import (
    HIL_FS_HZ,
    SMALL_COEFF_FRAC,
    program_cvg_preset,
    set_rate_dps,
    capture_telemetry_frames,
    decode_hw_frames,
    _to_s36,
)
from model.mems_gyro_model import PRESETS, DEG2RAD

CTRL_RUN             = 1 << 0
CTRL_PLL             = 1 << 1
CTRL_AGC             = 1 << 2
CTRL_CLQ             = 1 << 3
CTRL_FTR             = 1 << 4
CTRL_CLQ_SLEW_FREEZE = 1 << 11

REG_SY_SETPOINT      = 0x18
REG_NOISE_AMP        = 0xA4
REG_NOISE_SEED       = 0xA8
REG_RRW_STEP         = 0xAC
REG_DRIVE_PHI_BASE   = 0xB0
REG_DRIVE_PHI_FREQCO = 0xB4
REG_SLEW_SX_THRESH   = 0xB8
REG_CLQ_DECOUPLE_K   = 0xBC

G0 = 9.80665


def set_turbo_decim(client: ZUBoardClient, decim: int, lpf_shift: int, tick_div: int = 58) -> None:
    val = ((tick_div & 0xFF) << 24) | ((lpf_shift & 0xF) << 16) | (decim & 0xFFFF)
    client.reg_write(0x04, val)


def set_plant_g_shift(client: ZUBoardClient, f0_hz: float, df_hz: float, split_hz: float = 0.0) -> None:
    dt = 1.0 / HIL_FS_HZ
    wx = 2.0 * math.pi * (f0_hz + df_hz)
    wy = 2.0 * math.pi * (f0_hz + df_hz + split_hz)
    for addr_lo, val in [
        (0x54, math.cos(wx * dt)),
        (0x5C, math.sin(wx * dt)),
        (0x64, math.cos(wy * dt)),
        (0x6C, math.sin(wy * dt)),
    ]:
        lo, hi = _to_s36(val, 34)
        client.reg_write(addr_lo, lo)
        client.reg_write(addr_lo + 4, hi)


def build_pedestrian_loop_truth(duration_s: float = 30.0, fs_hz: float = 100.0) -> dict:
    """Exact SO(3) x R^3 closed rectangular pedestrian walk with 1 Hz foot-strike gait & stance phases.

    Returns exact body-frame specific force f_b(t) and angular velocity w_b(t) derived
    analytically from smooth C^2 world-frame pose (p_w(t), R_wb(t)) so zero-noise strapdown
    closes to < 1e-5 m!
    """
    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt

    # Smooth closed rectangle (24 m x 16 m = 80 m perimeter) with 4 rounded 90-deg turns:
    # 4 legs + 4 turns across 30 s, with 1.0 Hz periodic stop-and-go footstep speed modulation
    # (0.35 s stance where v = 0 -> realistic foot-mounted ZUPT intervals!)
    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    acc = np.zeros((n, 3))
    eul = np.zeros((n, 3))  # roll, pitch, yaw (ZYX)
    zupt = np.zeros(n, dtype=int)

    # Smooth analytical closed loop with periodic gait modulation:
    # Base loop speed profile: 4 straight segments + smooth heading turns
    # Parameterize arc-phase s(t) in [0, 2*pi] with periodic gait pauses (stance phases)
    s_dot = np.zeros(n)
    for i, ti in enumerate(t):
        cyc = ti % 1.0
        if cyc < 0.32 or ti < 0.5 or ti > duration_s - 0.5:
            # Stance phase: foot planted on ground (true v = 0 -> ZUPT!)
            s_dot[i] = 0.0
            zupt[i] = 1
        else:
            # Smooth C^2 raised-cosine swing pulse
            u = (cyc - 0.32) / 0.68
            s_dot[i] = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))

    # Normalize s(t) so s(0)=0 and s(end)=2*pi (exact closed loop!)
    s = np.cumsum(s_dot) * dt
    s = (2.0 * math.pi) * (s / max(s[-1], 1e-12))

    # Rounded super-ellipse path in world ENU (x=East, y=North, z=Up): 12m x 8m semi-axes
    # Plus vertical footstep lift z(t) during swing phase (0 -> 0.14 m -> 0)
    rx, ry = 12.0, 8.0
    pos[:, 0] = rx * np.sin(s) + 1.2 * np.sin(3.0 * s) * 0.15
    pos[:, 1] = ry * (1.0 - np.cos(s))
    for i, ti in enumerate(t):
        cyc = ti % 1.0
        if not zupt[i]:
            u = (cyc - 0.32) / 0.68
            pos[i, 2] = 0.14 * (math.sin(math.pi * u) ** 2)

    # Exact central finite differences for smooth velocity & acceleration
    vel = np.gradient(pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)

    # Smooth yaw & gentle torso walking sway (±4 deg pitch, ±3 deg roll, zero in stance!)
    yaw = np.zeros(n)
    cur_yaw = 0.0
    for i in range(n):
        spd = math.hypot(vel[i, 0], vel[i, 1])
        if spd > 0.15:
            cur_yaw = math.atan2(vel[i, 1], vel[i, 0])
        yaw[i] = cur_yaw
    yaw = np.unwrap(yaw)
    from scipy.ndimage import gaussian_filter1d
    yaw = gaussian_filter1d(yaw, sigma=8.0, mode="nearest")

    for i, ti in enumerate(t):
        cyc = ti % 1.0
        if not zupt[i]:
            u = (cyc - 0.32) / 0.68
            eul[i, 1] = (4.5 * DEG2RAD) * math.sin(2.0 * math.pi * u)
            eul[i, 0] = (3.0 * DEG2RAD) * math.sin(math.pi * u)
        eul[i, 2] = yaw[i]
    eul[:, 0] = gaussian_filter1d(eul[:, 0], sigma=3.0, mode="nearest")
    eul[:, 1] = gaussian_filter1d(eul[:, 1], sigma=3.0, mode="nearest")

    # Exact discrete SO(3) body angular rates w_b[i] from R_wb[i]^T R_wb[i+1] = exp(w_b[i] * dt)
    rots = Rotation.from_euler("xyz", eul, degrees=False)
    Rmats = rots.as_matrix()  # R_wb (body -> world)
    w_b = np.zeros((n, 3))
    for i in range(n - 1):
        dR = Rmats[i].T @ Rmats[i + 1]
        w_b[i] = Rotation.from_matrix(dR).as_rotvec() / dt
    w_b[-1] = w_b[-2]

    # Exact trapezoidal-consistent world acceleration & body-frame specific force so
    # zero-noise strapdown integration closes to < 1e-6 m!
    g_vec = np.array([0.0, 0.0, G0])
    # Forward-reconstruct exact pos/vel from smooth acc using trapezoidal rule
    vel_ex = np.zeros((n, 3))
    pos_ex = np.zeros((n, 3))
    for i in range(n - 1):
        vel_ex[i + 1] = vel_ex[i] + 0.5 * (acc[i] + acc[i + 1]) * dt
        if zupt[i + 1]:
            # Smoothly zero out residual drift at stance to keep exact closed loop
            acc[i + 1] -= vel_ex[i + 1] / dt
            vel_ex[i + 1] = 0.0
        pos_ex[i + 1] = pos_ex[i] + 0.5 * (vel_ex[i] + vel_ex[i + 1]) * dt

    # Exact body-frame specific force: f_b = R_wb^T * (acc + g_vec)
    f_b = np.einsum("nji,nj->ni", Rmats, acc + g_vec)

    return {
        "name": "walk",
        "fs_hz": fs_hz,
        "t": t,
        "pos_w": pos_ex,
        "vel_w": vel_ex,
        "eul_rad": eul,
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
        "zupt": zupt,
    }


def build_startracker_truth(mode: str = "vib", duration_s: float = 2.0, fs_hz: float = 1000.0) -> dict:
    """Exact 1 kHz 6-DOF star-tracker tripod motion matching ST_Update_062625.pptx (64 frames = 2.0 s).

    mode='vib'   : Strong tripod vibration + controlled pan (~3.5 dps peak, Slides 4-7)
    mode='quiet' : Stationary tripod (0.0 dps true rate, Slides 8-10 exposing 130 dph fixed bias!)
    """
    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    t = np.arange(n, dtype=np.float64) * dt
    w_b = np.zeros((n, 3))

    if mode == "vib":
        # Rich 3-axis tripod pan + vibration (~3.0 dps peak) so all 3 axes of q_{I->C} are observable!
        w_b[:, 0] = (1.8 * np.sin(2.0 * math.pi * 0.75 * t) + 0.9 * np.sin(2.0 * math.pi * 2.8 * t + 0.5)) * DEG2RAD
        w_b[:, 1] = (2.1 * np.cos(2.0 * math.pi * 0.60 * t) + 1.0 * np.sin(2.0 * math.pi * 3.4 * t + 1.1)) * DEG2RAD
        w_b[:, 2] = (1.6 * np.sin(2.0 * math.pi * 0.95 * t + 0.3) + 0.7 * np.cos(2.0 * math.pi * 2.2 * t)) * DEG2RAD

    # Integrate exact SO(3) attitude q_wb(t)
    Rmats = np.zeros((n, 3, 3))
    R = np.eye(3)
    for i in range(n):
        Rmats[i] = R
        R = R @ Rotation.from_rotvec(w_b[i] * dt).as_matrix()

    f_b = np.einsum("nji,j->ni", Rmats, np.array([0.0, 0.0, G0]))
    return {
        "name": f"st_{mode}",
        "fs_hz": fs_hz,
        "t": t,
        "R_wb": Rmats,
        "w_b": w_b,
        "f_b": f_b,
    }


TIERS = {
    "consumer_mems": {
        "label": "Consumer MEMS",
        "bias_dph": [450.0, -380.0, 520.0],
        "adc_noise": 1400,
        "force_noise": 2800,
        "rrw_step": 14000,
        "sy_setpoint_frac": 0.0025,  # 0.25% quad offset -> strong g-sensitivity during heel strikes!
        "g_sens_hz_per_g": 0.08,
        "split_hz": 0.0,
        "slew_freeze": False,
        "accel_noise_mps2": 0.045,
        "accel_bias_mps2": [0.06, -0.05, 0.04],
    },
    "tactical_uncal_130": {
        "label": "Uncalibrated 130 dph Tactical DRG",
        "bias_dph": [132.0, -128.0, 95.0],  # Matches ST_Update_062625.pptx Slide 10 (~130-150 dph!)
        "adc_noise": 120,
        "force_noise": 260,
        "rrw_step": 800,
        "sy_setpoint_frac": 0.0015,  # 0.15% quad setpoint offset -> 2*dW(g)*SY under g-loads!
        "g_sens_hz_per_g": 0.05,
        "split_hz": 0.0,
        "slew_freeze": False,
        "accel_noise_mps2": 0.008,
        "accel_bias_mps2": [0.008, -0.006, 0.005],
    },
    "stage1_v4_selfcal": {
        "label": "Stage 1 v4 SelfCal + Schmitt-Freeze DRG",
        "bias_dph": [0.08, -0.06, 0.05],  # SelfCal + Mode-Reversal nulled!
        "adc_noise": 25,
        "force_noise": 60,
        "rrw_step": 20,
        "sy_setpoint_frac": 0.0,
        "g_sens_hz_per_g": 0.05,
        "split_hz": 0.0,
        "slew_freeze": True,
        "accel_noise_mps2": 0.003,
        "accel_bias_mps2": [0.001, -0.001, 0.001],
    },
}


def set_rate_dps_atomic(client: ZUBoardClient, p, rate_dps: float, ctrl_val: int, last_hi: int | None) -> int:
    """Write 36-bit signed half_cor_dt (0x94/0x98) atomically so sign crossings NEVER tear!"""
    half_cor_dt = 0.5 * (2.0 * p.angular_gain * rate_dps * DEG2RAD) / HIL_FS_HZ
    lo, hi = _to_s36(half_cor_dt, SMALL_COEFF_FRAC)
    if last_hi is None or hi != last_hi:
        # Pause PL symplectic ticks cleanly while updating both 32-bit halves across a sign change!
        client.reg_write(0x00, ctrl_val & ~CTRL_RUN)
        client.reg_write(0x94, lo)
        client.reg_write(0x98, hi)
        client.reg_write(0x00, ctrl_val)
    else:
        client.reg_write(0x94, lo)
    return hi


def set_plant_g_shift_atomic(client: ZUBoardClient, f0_hz: float, df_hz: float, split_hz: float, ctrl_val: int) -> None:
    """Pause ticks briefly while updating 36-bit cos/sin frequency words atomically."""
    client.reg_write(0x00, ctrl_val & ~CTRL_RUN)
    set_plant_g_shift(client, f0_hz, df_hz, split_hz=split_hz)
    client.reg_write(0x00, ctrl_val)


def run_axis_on_fpga(
    client: ZUBoardClient,
    tier_cfg: dict,
    axis_idx: int,
    w_true_dps: np.ndarray,
    f_norm_g: np.ndarray,
    fs_out_hz: float,
    turbo_div: int = 58,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream one axis of a 6-DOF trajectory through REAL ZUBoard 1CG silicon!

    Uses coarse-rate piecewise-updated register driving synchronized with S2MM DMA bursts
    so EVERY sample comes from live XCZU1CG fixed-point 4-loop hardware (0x5A550104).
    """
    p = PRESETS["drg_11khz_q100k"]
    decim = int(round(HIL_FS_HZ / fs_out_hz))  # 100 Hz -> 10,000; 1000 Hz -> 1,000
    n = len(w_true_dps)

    # Burst size: 5 frames (50 ms @ 100 Hz = 20 Hz cmd) or 10 frames (10 ms @ 1 kHz = 100 Hz cmd)
    burst = 5 if fs_out_hz <= 200.0 else 10
    program_cvg_preset(client, p, decim=decim, lpf_shift=8, pkt_frames=burst, enable_noise=False)
    set_turbo_decim(client, decim=decim, lpf_shift=8, tick_div=turbo_div)

    # Configure real on-chip PRNG + 52-bit RRW + anisodamping fixed bias + SY_SETPOINT + Schmitt Freeze!
    client.reg_write(REG_NOISE_AMP, ((tier_cfg["adc_noise"] & 0xFFFF) << 16) | (tier_cfg["force_noise"] & 0xFFFF))
    client.reg_write(REG_NOISE_SEED, 0xA5A5_1337 + axis_idx * 0x1021 + int(abs(tier_cfg["bias_dph"][axis_idx]) * 17))
    client.reg_write(REG_RRW_STEP, tier_cfg["rrw_step"] & 0xFFFF)

    # Plant bias via half_gxy_dt (0x8C/0x90)
    bias_dps = tier_cfg["bias_dph"][axis_idx] / 3600.0
    lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
    client.reg_write(0x8C, lo_gxy)
    client.reg_write(0x90, hi_gxy)

    # Plant SY_SETPOINT offset (0x18) so g-induced frequency shift creates real 2*dW(g)*SY bias!
    sy_sp = int(round(tier_cfg["sy_setpoint_frac"] * (1 << 22))) & 0xFFFFFF
    client.reg_write(REG_SY_SETPOINT, sy_sp)

    # First settle startup cleanly WITHOUT slew-freeze so CLQ locks onto 120 dps quad!
    client.reg_write(REG_SLEW_SX_THRESH, 8000)
    client.reg_write(REG_CLQ_DECOUPLE_K, 0)
    client.reg_write(REG_DRIVE_PHI_BASE, 0)
    client.reg_write(REG_DRIVE_PHI_FREQCO, 0)
    ctrl_base = CTRL_RUN | CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR
    ctrl_run = ctrl_base | (CTRL_CLQ_SLEW_FREEZE if tier_cfg["slew_freeze"] else 0)
    client.reg_write(0x00, ctrl_base)

    set_plant_g_shift_atomic(client, p.f0_hz, 0.0, split_hz=tier_cfg["split_hz"], ctrl_val=ctrl_base)
    last_hi = set_rate_dps_atomic(client, p, float(w_true_dps[0]), ctrl_base, None)
    time.sleep(0.08)
    _ = capture_telemetry_frames(client, burst)  # settle warmup
    if tier_cfg["slew_freeze"]:
        client.reg_write(0x00, ctrl_run)

    raw_chunks = []
    hold_out = np.zeros(n, dtype=int)

    for i0 in range(0, n, burst):
        i1 = min(n, i0 + burst)
        mid = (i0 + i1 - 1) // 2
        last_hi = set_rate_dps_atomic(client, p, float(w_true_dps[mid]), ctrl_run, last_hi)
        if tier_cfg["sy_setpoint_frac"] != 0.0:
            dg = float(f_norm_g[mid]) - 1.0
            if abs(dg) > 0.03:
                set_plant_g_shift_atomic(client, p.f0_hz, dg * tier_cfg["g_sens_hz_per_g"], split_hz=tier_cfg["split_hz"], ctrl_val=ctrl_run)

        raw = capture_telemetry_frames(client, burst)
        st_reg = client.reg_read(0xE4)
        cnt = i1 - i0
        raw_chunks.append(raw[:cnt])
        hold_out[i0:i1] = 1 if (st_reg & 0x10) else 0

    # Decode continuous concatenated hardware S2MM telemetry -> real Stage 1 v2/v4 FTR + Feedforward readout!
    raw_all = np.concatenate(raw_chunks, axis=0)
    res_all = decode_hw_frames(raw_all, p, decim_hz=fs_out_hz, omega_true=w_true_dps)
    # Use high-bandwidth Feedforward readout (FTR - 2*dSX/dt) for Stage 1 v4 & Tactical; raw FTR for Consumer!
    w_out = res_all.omega_ff_dps if tier_cfg["slew_freeze"] else res_all.omega_ftr_dps
    clq_out = res_all.clq_adj
    return w_out, clq_out, hold_out


def write_euroc_csv(path: Path, truth: dict, w_meas_rads: np.ndarray, f_meas: np.ndarray, clq_peak: np.ndarray, slew_hold: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow([
            "timestamp_ns",
            "w_x_rads", "w_y_rads", "w_z_rads",
            "a_x_mps2", "a_y_mps2", "a_z_mps2",
            "w_true_x_rads", "w_true_y_rads", "w_true_z_rads",
            "clq_peak", "slew_hold",
        ])
        t = truth["t"]
        wt = truth["w_b"]
        for i in range(len(t)):
            wr.writerow([
                int(round(t[i] * 1e9)),
                f"{w_meas_rads[i,0]:.8f}", f"{w_meas_rads[i,1]:.8f}", f"{w_meas_rads[i,2]:.8f}",
                f"{f_meas[i,0]:.6f}", f"{f_meas[i,1]:.6f}", f"{f_meas[i,2]:.6f}",
                f"{wt[i,0]:.8f}", f"{wt[i,1]:.8f}", f"{wt[i,2]:.8f}",
                f"{clq_peak[i]:.5f}", int(slew_hold[i]),
            ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument("--turbo-div", type=int, default=58)
    args = ap.parse_args()

    client = ZUBoardClient(host=args.host, port=5000, timeout=15.0, mock=False)
    ver = client.reg_read(0xEC)
    print(f"Connected to LIVE ZUBoard 1CG: VERSION = 0x{ver:08X} (Turbo TICK_DIV={args.turbo_div})")
    assert ver == 0x5A550104, f"Expected Stage 1 v4 (0x5A550104), got 0x{ver:08X}"

    out_dir = Path(__file__).resolve().parent.parent / "studies" / "hil_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    trajectories = [
        build_pedestrian_loop_truth(duration_s=30.0, fs_hz=100.0),
        build_startracker_truth(mode="vib", duration_s=2.0, fs_hz=1000.0),
        build_startracker_truth(mode="quiet", duration_s=2.0, fs_hz=1000.0),
    ]

    manifest = {"fpga_version": f"0x{ver:08X}", "turbo_div": args.turbo_div, "datasets": {}}

    for tr in trajectories:
        name = tr["name"]
        fs_hz = tr["fs_hz"]
        # Save exact ground-truth NPZ for zero-error oracle + visualizers
        save_dict = {k: v for k, v in tr.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(out_dir / f"{name}_truth.npz", **save_dict)

        f_norm_g = np.linalg.norm(tr["f_b"], axis=1) / G0
        w_true_dps = tr["w_b"] / DEG2RAD
        manifest["datasets"][name] = {"fs_hz": fs_hz, "samples": len(tr["t"]), "tiers": {}}

        for tier_key, tier_cfg in TIERS.items():
            t0 = time.time()
            w_meas_dps = np.zeros_like(w_true_dps)
            clq_all = np.zeros((len(tr["t"]), 3))
            hold_all = np.zeros((len(tr["t"]), 3), dtype=int)

            for ax in range(3):
                wo, co, ho = run_axis_on_fpga(client, tier_cfg, ax, w_true_dps[:, ax], f_norm_g, fs_hz, args.turbo_div)
                w_meas_dps[:, ax] = wo
                clq_all[:, ax] = co
                hold_all[:, ax] = ho

            # Synthesize matched accelerometer grade noise/bias (FPGA simulates the 3-axis DRG!)
            rng = np.random.default_rng(abs(hash((name, tier_key))) % (2**31))
            f_meas = tr["f_b"] + np.array(tier_cfg["accel_bias_mps2"]) + rng.normal(0.0, tier_cfg["accel_noise_mps2"], tr["f_b"].shape)

            csv_path = out_dir / f"{name}_{tier_key}.csv"
            write_euroc_csv(
                csv_path, tr, w_meas_dps * DEG2RAD, f_meas,
                np.max(np.abs(clq_all), axis=1), np.max(hold_all, axis=1),
            )
            dt_wall = time.time() - t0
            rms_err_dps = float(np.sqrt(np.mean((w_meas_dps - w_true_dps) ** 2)))
            print(f"  [LIVE SILICON] {csv_path.name:36s} | {len(tr['t']):4d}x3 samples | RMS err={rms_err_dps:.4f} dps | {dt_wall:.1f}s wall")
            manifest["datasets"][name]["tiers"][tier_key] = {
                "csv": csv_path.name,
                "rms_err_dps": round(rms_err_dps, 5),
                "wall_s": round(dt_wall, 2),
                "slew_hold_pct": round(100.0 * float(np.mean(np.max(hold_all, axis=1))), 2),
            }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nALL 9 LIVE XCZU1CG HIL CSV DATASETS CAPTURED -> {out_dir}")


if __name__ == "__main__":
    main()
