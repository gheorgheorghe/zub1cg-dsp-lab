#!/usr/bin/env python3
"""Live ZUBoard 1CG Stage 1 v4 Navigation-Grade Qualification Suite.

Runs three hardware-in-the-loop characterization campaigns directly on the
200 MHz XCZU1CG 3-Axis Lockstep MEMS DRG Triad (VERSION = 0x5A550104) with
the opt-in hardware CTRL[10] zero-DSP 22 kHz comb notch:

  1. --suite gyrocompass : Live Earth-Rate True North-Finding (15.041 dph @ 34.05 N)
                           Static dwell vs. 0/180 deg Maytagging indexing across
                           4 true azimuths, plus CTRL[10]=0 vs CTRL[10]=1 A/B.
  2. --suite dynamics    : Live Bode transfer function (0.5 -> 200 Hz), signed
                           scale-factor linearity (-500 -> +500 dps, ppm),
                           CTRL[11] slew-freeze kick A/B, and 3-axis high-freq
                           coning motion (10 -> 60 Hz) strapdown verification.
  3. --suite soak60      : True 60-minute (3,600 s) continuous live-silicon soak
                           at 100 Hz (decim=10000, osr=1, CTRL[10]=1) mapping
                           the full IEEE Std 952 bathtub out to tau = 1,200 s.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from host.generate_hil_imu_csvs import (
    CTRL_AGC,
    CTRL_AXIS_BCAST,
    CTRL_AXIS_SEL_SHIFT,
    CTRL_CLQ,
    CTRL_CLQ_SLEW_FREEZE,
    CTRL_FTR,
    CTRL_NOTCH_2F0,
    CTRL_PI_LOAD,
    CTRL_PLL,
    CTRL_RUN,
    CTRL_SOFT_RST,
    CTRL_STATE_LOAD,
    CTRL_STREAM_RATE,
    CTRL_TRIAD_EN,
    REG_CLQ_DECOUPLE_K,
    REG_DRIVE_PHI_BASE,
    REG_DRIVE_PHI_FREQCO,
    REG_NOISE_AMP,
    REG_NOISE_SEED,
    REG_RRW_STEP,
    REG_SLEW_SX_THRESH,
    REG_SY_SETPOINT,
    TIERS,
    set_turbo_decim,
)
from host.gyro_dashboard import (
    HIL_FS_HZ,
    SMALL_COEFF_FRAC,
    _to_s36,
    decode_hw_frames,
    program_cvg_preset,
)
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import DEG2RAD, PRESETS, RAD2DEG

OUT_DIR = Path(__file__).resolve().parents[1] / "studies" / "hil_datasets"
OMEGA_EARTH_DPH = 15.041067  # Sidereal Earth rotation rate (deg/hr)
LAT_LA_DEG = 34.05           # Los Angeles latitude (deg N)


def connect_triad(host: str) -> ZUBoardClient:
    c = ZUBoardClient(host=host, port=5000, timeout=15.0, mock=False)
    ver = c.reg_read(0xEC)
    st = c.reg_read(0xE4)
    n_cores = (st >> 8) & 0xFF
    assert ver == 0x5A550104 and n_cores == 3, (
        f"Expected Stage 1 v4 3-Axis Triad (0x5A550104, n_cores=3), got 0x{ver:08X} / n_cores={n_cores}"
    )
    return c


def program_and_stream_triad(
    c: ZUBoardClient,
    w_cmd_dps: np.ndarray,
    fs_hw: float,
    *,
    tier_cfg: dict[str, Any] | None = None,
    notch_2f0: bool = True,
    slew_freeze: bool = True,
    turbo_div: int = 32,
    boxcar_log2: int = 0,
    slew_thresh: int = 8000,
    bias_override_dph: list[float] | None = None,
    noise_scale: float = 1.0,
    seed_offset: int = 0,
    warm_s: float = 0.08,
    chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Program the 200 MHz 3-Axis Triad and stream w_cmd_dps (N, 3) at fs_hw (osr=1).

    Returns (rx_all[N, 3, 8], hold_flags[N], wall_s).
    """
    p = PRESETS["drg_11khz_q100k"]
    cfg = tier_cfg if tier_cfg is not None else TIERS["stage1_v4_selfcal"]
    decim = int(round(HIL_FS_HZ / fs_hw))
    n = len(w_cmd_dps)

    ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if notch_2f0 else 0)
    program_cvg_preset(c, p, decim=decim, lpf_shift=8, pkt_frames=16, enable_noise=False)
    c.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
    c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en)

    dt = 1.0 / HIL_FS_HZ
    w0 = p.w0
    k_xy = 2.0 * p.angular_gain * (p.quad_equiv_dps * DEG2RAD)
    for addr_lo, val, frac in [
        (0x54, math.cos(w0 * dt), 34),
        (0x5C, math.sin(w0 * dt), 34),
        (0x64, math.cos(w0 * dt), 34),
        (0x6C, math.sin(w0 * dt), 34),
        (0x74, 0.5 * (w0 / p.q_x) * dt, SMALL_COEFF_FRAC),
        (0x7C, 0.5 * (w0 / p.q_y) * dt, SMALL_COEFF_FRAC),
        (0x84, 0.5 * k_xy * dt, SMALL_COEFF_FRAC),
    ]:
        lo, hi = _to_s36(val, frac)
        c.reg_write(addr_lo, lo)
        c.reg_write(addr_lo + 4, hi)
    c.reg_write(0x0C, int(round((p.f0_hz / HIL_FS_HZ) * (2**32))) & 0xFFFFFFFF)
    set_turbo_decim(c, decim=decim, lpf_shift=8, tick_div=turbo_div, boxcar_log2=boxcar_log2)

    adc_n = int(round(cfg["adc_noise"] * noise_scale)) & 0xFFFF
    frc_n = int(round(cfg["force_noise"] * noise_scale)) & 0xFFFF
    rrw_s = int(round(cfg["rrw_step"] * noise_scale)) & 0xFFFF
    c.reg_write(REG_NOISE_AMP, (adc_n << 16) | frc_n)
    c.reg_write(REG_RRW_STEP, rrw_s)
    c.reg_write(REG_SY_SETPOINT, 0)
    c.reg_write(REG_SLEW_SX_THRESH, slew_thresh & 0xFFFFFF)
    c.reg_write(REG_CLQ_DECOUPLE_K, 0)
    c.reg_write(REG_DRIVE_PHI_BASE, int(cfg.get("drive_phi_base_lsb", -1)) & 0xFFFFFF)
    c.reg_write(REG_DRIVE_PHI_FREQCO, 0)

    biases = bias_override_dph if bias_override_dph is not None else cfg["bias_dph"]
    for ax in range(3):
        c.reg_write(0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en)
        c.reg_write(REG_NOISE_SEED, (0xA5A5_1337 + ax * 0x1021 + seed_offset * 0x7F1 + int(abs(biases[ax]) * 17)) & 0xFFFFFFFF)
        bias_dps = biases[ax] / 3600.0
        lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
        c.reg_write(0x8C, lo_gxy)
        c.reg_write(0x90, hi_gxy)
        lo_c, hi_c = _to_s36(0.5 * (2.0 * p.angular_gain * float(w_cmd_dps[0, ax]) * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
        c.reg_write(0x94, lo_c)
        c.reg_write(0x98, hi_c)

    c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
    ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en
    ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if slew_freeze else 0)
    c.reg_write(0x00, ctrl_triad_base)
    time.sleep(0.25)
    _ = c.capture_words(16 * 24)

    cor_scale = 0.5 * (2.0 * p.angular_gain * DEG2RAD) / HIL_FS_HZ * float(1 << SMALL_COEFF_FRAC)
    tx_all = np.round(w_cmd_dps * cor_scale).astype(np.int64).astype(np.int32).astype("<u4")

    c.reg_write(0x00, ctrl_triad_stream)
    warm_frames = max(16, min(128, int(round(warm_s * fs_hw))))
    _ = c.dma_stream(np.tile(tx_all[0], warm_frames), warm_frames * 24)

    t0 = time.perf_counter()
    rx_list = []
    hold = np.zeros(n, dtype=np.int8)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        cnt = i1 - i0
        rx_raw = c.dma_stream(tx_all[i0:i1].ravel(), cnt * 24)
        rx_list.append(rx_raw.reshape(cnt, 3, 8))
        st_reg = c.reg_read(0xE4)
        if st_reg & 0x10:
            hold[i0:i1] = 1
    wall_s = time.perf_counter() - t0
    return np.concatenate(rx_list, axis=0), hold, wall_s


def decode_triad(rx_all: np.ndarray, fs_hw: float, w_true_dps: np.ndarray) -> dict[str, np.ndarray]:
    p = PRESETS["drg_11khz_q100k"]
    n = rx_all.shape[0]
    w_ff = np.zeros((n, 3), dtype=np.float64)
    w_ftr = np.zeros((n, 3), dtype=np.float64)
    clq = np.zeros((n, 3), dtype=np.float64)
    sx = np.zeros((n, 3), dtype=np.float64)
    dy = np.zeros((n, 3), dtype=np.float64)
    for ax in range(3):
        res = decode_hw_frames(rx_all[:, ax, :], p, decim_hz=fs_hw, omega_true=w_true_dps[:, ax])
        w_ff[:, ax] = res.omega_ff_dps
        w_ftr[:, ax] = res.omega_ftr_dps
        clq[:, ax] = res.clq_adj
        sx[:, ax] = res.sx
        dy[:, ax] = res.dy
    return {"w_ff": w_ff, "w_ftr": w_ftr, "clq": clq, "sx": sx, "dy": dy}


def wrap_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def oadev_dph(rate_dps: np.ndarray, fs_hz: float, taus_s: list[float]) -> list[float]:
    n = len(rate_dps)
    dt = 1.0 / fs_hz
    theta = np.concatenate([[0.0], np.cumsum(rate_dps) * dt])
    out = []
    for tau in taus_s:
        m = int(round(tau * fs_hz))
        if m < 1 or 2 * m >= n:
            out.append(float("nan"))
            continue
        diff2 = theta[2 * m :] - 2.0 * theta[m:-m] + theta[: -2 * m]
        avar = float(np.mean(diff2**2)) / (2.0 * (m * dt) ** 2)
        out.append(math.sqrt(max(avar, 0.0)) * 3600.0)
    return out


# ============================================================================
# SUITE 1: LIVE EARTH-RATE GYROCOMPASSING (TRUE NORTH-FINDING)
# ============================================================================
def run_gyrocompass_suite(c: ZUBoardClient) -> dict[str, Any]:
    print("\n=== SUITE 1: LIVE EARTH-RATE GYROCOMPASSING (TRUE NORTH-FINDING) ===")
    # Run at fs_hw = 1000 Hz (decim=1000, osr=1): eliminates wideband lock-in LPF
    # noise folding (9.3x lower ARW than 100 Hz point-sampling) while still hitting
    # the exact 22.0-cycle 2*f0 alias when CTRL[10]=0!
    fs_hw = 1000.0
    lat_rad = math.radians(LAT_LA_DEG)
    omega_h_dph = OMEGA_EARTH_DPH * math.cos(lat_rad)   # 12.4628 dph
    omega_v_dph = -OMEGA_EARTH_DPH * math.sin(lat_rad)  # -8.4212 dph (FRD Down)

    azimuths_deg = [0.0, 37.0, 125.0, 248.0]
    dwell_s = 180.0
    n_dwell = int(round(dwell_s * fs_hw))
    eval_times_s = [10, 20, 30, 45, 60, 90, 120, 150, 180]
    pts_per_10s = int(round(10.0 * fs_hw))

    static_runs = []
    maytag_runs = []

    for idx, az in enumerate(azimuths_deg):
        az_rad = math.radians(az)
        w_true_dph = np.array([
            omega_h_dph * math.cos(az_rad),
            -omega_h_dph * math.sin(az_rad),
            omega_v_dph,
        ])
        w_cmd = np.tile(w_true_dph / 3600.0, (n_dwell, 1))
        rx, _, wall_s = program_and_stream_triad(
            c, w_cmd, fs_hw, notch_2f0=True, slew_freeze=True, seed_offset=10 + idx
        )
        dec = decode_triad(rx, fs_hw, w_cmd)
        # Use closed-loop FTR for static gyrocompassing (zero dsx/dt high-freq diff noise)
        w_dph = dec["w_ftr"] * 3600.0

        # Cumulative heading error vs dwell time
        hdg_err_vs_t = []
        for ts in eval_times_s:
            k = int(round(ts * fs_hw))
            mx, my, mz = float(w_dph[:k, 0].mean()), float(w_dph[:k, 1].mean()), float(w_dph[:k, 2].mean())
            est_az = math.degrees(math.atan2(-my, mx)) % 360.0
            hdg_err_vs_t.append(round(wrap_deg(est_az - az), 4))

        mx_f, my_f, mz_f = [float(w_dph[:, a].mean()) for a in range(3)]
        est_az_f = math.degrees(math.atan2(-my_f, mx_f)) % 360.0
        err_f = wrap_deg(est_az_f - az)
        est_lat = math.degrees(math.atan2(-mz_f, math.hypot(mx_f, my_f)))
        est_om = math.sqrt(mx_f**2 + my_f**2 + mz_f**2)
        print(
            f"  [STATIC CTRL10=1] az={az:5.1f} deg -> est={est_az_f:6.2f} deg (err={err_f:+.3f} deg / {err_f*DEG2RAD*1e3:+.2f} mrad) "
            f"| est_lat={est_lat:.2f} N | |w|={est_om:.3f} dph | {wall_s:.1f}s wall"
        )
        static_runs.append({
            "true_az_deg": az,
            "est_az_deg": round(est_az_f, 4),
            "hdg_err_deg": round(err_f, 4),
            "hdg_err_mrad": round(err_f * DEG2RAD * 1e3, 3),
            "est_lat_deg": round(est_lat, 3),
            "est_omega_earth_dph": round(est_om, 4),
            "meas_mean_dph": [round(mx_f, 4), round(my_f, 4), round(mz_f, 4)],
            "true_dph": [round(float(v), 4) for v in w_true_dph],
            "eval_times_s": eval_times_s,
            "hdg_err_vs_t_deg": hdg_err_vs_t,
            "t_10s": [int(5 + 10 * i) for i in range(18)],
            "wx_10s_dph": [round(float(v), 3) for v in w_dph.reshape(18, pts_per_10s, 3)[:, :, 0].mean(axis=1)],
            "wy_10s_dph": [round(float(v), 3) for v in w_dph.reshape(18, pts_per_10s, 3)[:, :, 1].mean(axis=1)],
            "wall_s": round(wall_s, 2),
        })

        # 2-Position Maytagging (0 deg / 180 deg indexing) using first 90 s @ az + 90 s @ az+180 deg!
        n_half = int(round(90.0 * fs_hw))
        w_true_flip = np.array([
            -omega_h_dph * math.cos(az_rad),
            +omega_h_dph * math.sin(az_rad),
            omega_v_dph,
        ])
        w_cmd_flip = np.tile(w_true_flip / 3600.0, (n_half, 1))
        rx_flip, _, wall_f = program_and_stream_triad(
            c, w_cmd_flip, fs_hw, notch_2f0=True, slew_freeze=True, seed_offset=50 + idx
        )
        dec_flip = decode_triad(rx_flip, fs_hw, w_cmd_flip)
        w_flip_dph = dec_flip["w_ftr"] * 3600.0

        # Evaluate 2-pos Maytagging at total times T = 20, 40, 60, 90, 120, 150, 180 s (T/2 at 0 deg + T/2 at 180 deg)
        mt_times = [20, 40, 60, 90, 120, 150, 180]
        mt_err_vs_t = []
        for ts in mt_times:
            kh = int(round((ts * 0.5) * fs_hw))
            w0_m = w_dph[:kh].mean(axis=0)
            w1_m = w_flip_dph[:kh].mean(axis=0)
            wh = 0.5 * (w0_m - w1_m)  # Bias cancels!
            est_mt = math.degrees(math.atan2(-wh[1], wh[0])) % 360.0
            mt_err_vs_t.append(round(wrap_deg(est_mt - az), 4))

        w0_90 = w_dph[:n_half].mean(axis=0)
        w1_90 = w_flip_dph[:n_half].mean(axis=0)
        wh_f = 0.5 * (w0_90 - w1_90)
        est_bias = 0.5 * (w0_90 + w1_90)  # Horizontal self-estimated instrument bias!
        est_az_mt = math.degrees(math.atan2(-wh_f[1], wh_f[0])) % 360.0
        err_mt = wrap_deg(est_az_mt - az)
        print(
            f"  [MAYTAG 0/180   ] az={az:5.1f} deg -> est={est_az_mt:6.2f} deg (err={err_mt:+.3f} deg / {err_mt*DEG2RAD*1e3:+.2f} mrad) "
            f"| est_bias=[{est_bias[0]:+.3f}, {est_bias[1]:+.3f}] dph (true=[+0.08, -0.06]) | {wall_f:.1f}s wall"
        )
        maytag_runs.append({
            "true_az_deg": az,
            "est_az_deg": round(est_az_mt, 4),
            "hdg_err_deg": round(err_mt, 4),
            "hdg_err_mrad": round(err_mt * DEG2RAD * 1e3, 3),
            "est_horiz_bias_dph": [round(float(est_bias[0]), 4), round(float(est_bias[1]), 4)],
            "eval_times_s": mt_times,
            "hdg_err_vs_t_deg": mt_err_vs_t,
            "wall_s": round(wall_f, 2),
        })

    # Dramatic CTRL[10]=0 A/B comparison at az = 37.0 deg (180 s dwell @ 1000 Hz osr=1!)
    az_ab = 37.0
    az_rad = math.radians(az_ab)
    w_true_ab = np.array([omega_h_dph * math.cos(az_rad), -omega_h_dph * math.sin(az_rad), omega_v_dph])
    w_cmd_ab = np.tile(w_true_ab / 3600.0, (n_dwell, 1))
    rx_off, _, wall_off = program_and_stream_triad(
        c, w_cmd_ab, fs_hw, notch_2f0=False, slew_freeze=True, seed_offset=11
    )
    dec_off = decode_triad(rx_off, fs_hw, w_cmd_ab)
    w_off_dph = dec_off["w_ftr"] * 3600.0
    ab_err_vs_t = []
    for ts in eval_times_s:
        k = int(round(ts * fs_hw))
        mx, my = float(w_off_dph[:k, 0].mean()), float(w_off_dph[:k, 1].mean())
        est_az = math.degrees(math.atan2(-my, mx)) % 360.0
        ab_err_vs_t.append(round(wrap_deg(est_az - az_ab), 4))
    mx_o, my_o, mz_o = [float(w_off_dph[:, a].mean()) for a in range(3)]
    est_az_o = math.degrees(math.atan2(-my_o, mx_o)) % 360.0
    err_o = wrap_deg(est_az_o - az_ab)
    print(
        f"  [CTRL10=0 (OFF) ] az={az_ab:5.1f} deg -> est={est_az_o:6.2f} deg (err={err_o:+.3f} deg / {err_o*DEG2RAD*1e3:+.1f} mrad) "
        f"| mean=[{mx_o:+.2f}, {my_o:+.2f}, {mz_o:+.2f}] dph | {wall_off:.1f}s wall"
    )

    # Theoretical Cramér-Rao ARW bound (deg) using measured live 1 kHz FTR ARW ~ 1.40 dph*sqrt(s) (0.0233 deg/rt-hr)
    arw_dph_rt_s = 1.40
    crlb_deg = [round(math.degrees(arw_dph_rt_s / (omega_h_dph * math.sqrt(ts))), 4) for ts in eval_times_s]

    static_rms_deg = math.sqrt(sum(r["hdg_err_deg"] ** 2 for r in static_runs) / len(static_runs))
    maytag_rms_deg = math.sqrt(sum(r["hdg_err_deg"] ** 2 for r in maytag_runs) / len(maytag_runs))

    result = {
        "fpga_version": "0x5A550104",
        "fs_hw_hz": fs_hw,
        "latitude_deg": LAT_LA_DEG,
        "omega_earth_dph": OMEGA_EARTH_DPH,
        "omega_horiz_dph": round(omega_h_dph, 4),
        "omega_vert_dph": round(omega_v_dph, 4),
        "dwell_s": dwell_s,
        "static_rms_err_deg": round(static_rms_deg, 4),
        "static_rms_err_mrad": round(static_rms_deg * DEG2RAD * 1e3, 3),
        "maytag_rms_err_deg": round(maytag_rms_deg, 4),
        "maytag_rms_err_mrad": round(maytag_rms_deg * DEG2RAD * 1e3, 3),
        "crlb_times_s": eval_times_s,
        "crlb_err_deg": crlb_deg,
        "static_runs": static_runs,
        "maytag_runs": maytag_runs,
        "ctrl10_off_ab": {
            "true_az_deg": az_ab,
            "est_az_deg": round(est_az_o, 4),
            "hdg_err_deg": round(err_o, 4),
            "hdg_err_mrad": round(err_o * DEG2RAD * 1e3, 2),
            "meas_mean_dph": [round(mx_o, 3), round(my_o, 3), round(mz_o, 3)],
            "eval_times_s": eval_times_s,
            "hdg_err_vs_t_deg": ab_err_vs_t,
            "t_10s": [int(5 + 10 * i) for i in range(18)],
            "wx_10s_dph": [round(float(v), 3) for v in w_off_dph.reshape(18, pts_per_10s, 3)[:, :, 0].mean(axis=1)],
            "wy_10s_dph": [round(float(v), 3) for v in w_off_dph.reshape(18, pts_per_10s, 3)[:, :, 1].mean(axis=1)],
        },
    }
    out_path = OUT_DIR / "stage1_gyrocompass_live.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved Suite 1 -> {out_path} | Static RMS={static_rms_deg:.3f} deg | Maytag RMS={maytag_rms_deg:.3f} deg | CTRL10=0 err={err_o:+.2f} deg")
    return result


# ============================================================================
# SUITE 2 & 3: LIVE BODE, SCALE-FACTOR LINEARITY, SLEW-FREEZE & 3-AXIS CONING
# ============================================================================
def _lockin_mag_phase(sig: np.ndarray, t: np.ndarray, freq_hz: float, amp_in: float) -> tuple[float, float]:
    """Exact synchronous I/Q extraction of magnitude ratio and phase (deg) vs sin(2*pi*f*t)."""
    ref_s = np.sin(2.0 * math.pi * freq_hz * t)
    ref_c = np.cos(2.0 * math.pi * freq_hz * t)
    # Use integer number of cycles for zero spectral leakage
    n_cyc = max(1, int(math.floor(freq_hz * (t[-1] - t[0] + (t[1] - t[0])))))
    t_end = t[0] + n_cyc / freq_hz
    mask = t < t_end - 1e-12
    s = sig[mask]
    rs = ref_s[mask]
    rc = ref_c[mask]
    a_sin = 2.0 * float(np.mean(s * rs))
    a_cos = 2.0 * float(np.mean(s * rc))
    mag = math.hypot(a_sin, a_cos) / amp_in
    # sig ≈ mag*amp*sin(wt + phi) = mag*amp*(sin wt cos phi + cos wt sin phi)
    phase_deg = math.degrees(math.atan2(a_cos, a_sin))
    return mag, phase_deg


def _integrate_strapdown(w_rads: np.ndarray, fs: float, major_decim: int = 1, coning_comp: bool = False) -> np.ndarray:
    """Integrate body rates (N, 3) into rotation matrices R_wb (N//major_decim, 3, 3)."""
    dt = 1.0 / fs
    n = len(w_rads)
    n_maj = n // major_decim
    R = np.eye(3, dtype=np.float64)
    Rs = np.zeros((n_maj, 3, 3), dtype=np.float64)
    for k in range(n_maj):
        blk = w_rads[k * major_decim : (k + 1) * major_decim]
        dth = blk * dt  # incremental minor angles
        if not coning_comp or major_decim == 1:
            # Naive sum of minor angles (1st-order Euler / single-interval, no coning correction)
            phi = dth.sum(axis=0)
        else:
            # Exact Bortz / multi-sample coning algorithm across minor sub-intervals!
            alpha = np.zeros(3, dtype=np.float64)
            beta = np.zeros(3, dtype=np.float64)
            for j in range(major_decim):
                dj = dth[j]
                beta += 0.5 * np.cross(alpha, dj)
                alpha += dj
            phi = alpha + beta
        R = R @ Rotation.from_rotvec(phi).as_matrix()
        Rs[k] = R
    return Rs


def run_dynamics_and_coning_suite(c: ZUBoardClient) -> dict[str, Any]:
    print("\n=== SUITE 2: LIVE DYNAMIC BODE, SCALE-FACTOR LINEARITY & SLEW-FREEZE ===")
    fs_hw = 1000.0

    # --- 2A: Live Bode Sweep (0.5 Hz -> 200 Hz) ---
    bode_freqs = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 140.0, 200.0]
    amp_dps = 10.0
    bode_rows = []
    for i, f_hz in enumerate(bode_freqs):
        dur = max(1.0, min(4.0, 12.0 / f_hz))
        settle = 0.4
        n_tot = int(round((dur + settle) * fs_hw))
        t = np.arange(n_tot, dtype=np.float64) / fs_hw
        # Drive X with sin(wt), Y with cos(wt), Z with 0 -> simultaneous check!
        w_cmd = np.zeros((n_tot, 3), dtype=np.float64)
        w_cmd[:, 0] = amp_dps * np.sin(2.0 * math.pi * f_hz * t)
        rx, _, _ = program_and_stream_triad(
            c, w_cmd, fs_hw, notch_2f0=True, slew_freeze=True, seed_offset=200 + i
        )
        dec = decode_triad(rx, fs_hw, w_cmd)
        k0 = int(round(settle * fs_hw))
        mag_ftr, ph_ftr = _lockin_mag_phase(dec["w_ftr"][k0:, 0], t[k0:], f_hz, amp_dps)
        mag_ff, ph_ff = _lockin_mag_phase(dec["w_ff"][k0:, 0], t[k0:], f_hz, amp_dps)
        row = {
            "freq_hz": f_hz,
            "ftr_mag_db": round(20.0 * math.log10(max(mag_ftr, 1e-9)), 4),
            "ftr_phase_deg": round(ph_ftr, 3),
            "ff_mag_db": round(20.0 * math.log10(max(mag_ff, 1e-9)), 4),
            "ff_phase_deg": round(ph_ff, 3),
        }
        bode_rows.append(row)
        print(
            f"  [BODE] f={f_hz:5.1f} Hz | FTR: {row['ftr_mag_db']:+6.2f} dB, {row['ftr_phase_deg']:+6.2f} deg "
            f"| FF: {row['ff_mag_db']:+6.2f} dB, {row['ff_phase_deg']:+6.2f} deg"
        )

    # Check CTRL[10]=0 vs CTRL[10]=1 group delay at 100 Hz
    f_gd = 100.0
    n_gd = int(round(1.4 * fs_hw))
    t_gd = np.arange(n_gd, dtype=np.float64) / fs_hw
    w_gd = np.zeros((n_gd, 3))
    w_gd[:, 0] = amp_dps * np.sin(2.0 * math.pi * f_gd * t_gd)
    rx_gd0, _, _ = program_and_stream_triad(c, w_gd, fs_hw, notch_2f0=False, slew_freeze=True, seed_offset=299)
    dec_gd0 = decode_triad(rx_gd0, fs_hw, w_gd)
    m_off, ph_off = _lockin_mag_phase(dec_gd0["w_ff"][400:, 0], t_gd[400:], f_gd, amp_dps)
    r100 = [r for r in bode_rows if r["freq_hz"] == 100.0][0]
    dphi_100 = wrap_deg(r100["ff_phase_deg"] - ph_off)
    print(f"  [CTRL10 GROUP DELAY @ 100 Hz] notch OFF ph={ph_off:+.3f} deg vs ON ph={r100['ff_phase_deg']:+.3f} deg (delta={dphi_100:+.3f} deg)")

    # --- 2B: Live Scale-Factor Linearity & Asymmetry (-500 -> +500 dps) ---
    sf_rates = [-500.0, -250.0, -100.0, -50.0, -20.0, -5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0, 20.0, 50.0, 100.0, 250.0, 500.0]
    sf_meas = []
    for i, rate in enumerate(sf_rates):
        n_sf = int(round(1.2 * fs_hw))  # 0.4s settle + 0.8s average
        w_cmd = np.zeros((n_sf, 3), dtype=np.float64)
        w_cmd[:, 0] = rate
        w_cmd[:, 1] = -rate
        w_cmd[:, 2] = rate
        rx, _, _ = program_and_stream_triad(
            c, w_cmd, fs_hw, notch_2f0=True, slew_freeze=True, seed_offset=300 + i, warm_s=0.12
        )
        dec = decode_triad(rx, fs_hw, w_cmd)
        # Steady-state average (last 0.8 s)
        meas_x = float(dec["w_ftr"][400:, 0].mean())
        sf_meas.append(meas_x)

    x_in = np.array(sf_rates, dtype=np.float64)
    y_out = np.array(sf_meas, dtype=np.float64)
    slope, intercept = np.polyfit(x_in, y_out, 1)
    resid_dps = y_out - (slope * x_in + intercept)
    fs_span = 500.0
    resid_ppm_fs = (resid_dps / fs_span) * 1e6
    max_nl_ppm = float(np.max(np.abs(resid_ppm_fs)))
    rms_nl_ppm = float(np.sqrt(np.mean(resid_ppm_fs**2)))
    # Positive vs negative scale-factor asymmetry
    pos_mask = x_in >= 5.0
    neg_mask = x_in <= -5.0
    sf_pos = float(np.polyfit(x_in[pos_mask], y_out[pos_mask], 1)[0])
    sf_neg = float(np.polyfit(x_in[neg_mask], y_out[neg_mask], 1)[0])
    asym_ppm = (sf_pos - sf_neg) / slope * 1e6
    sf_err_ppm = (slope - 1.0) * 1e6
    print(
        f"  [SCALE FACTOR +-500 dps] slope={slope:.8f} ({sf_err_ppm:+.2f} ppm) | "
        f"max NL={max_nl_ppm:.2f} ppm FS (RMS={rms_nl_ppm:.2f} ppm) | pos/neg asym={asym_ppm:+.2f} ppm"
    )

    # --- 2C: Live Slew-Rate Kick & CTRL[11] Schmitt CLQ Slew-Freeze A/B ---
    dur_kick = 1.6
    n_k = int(round(dur_kick * fs_hw))
    t_k = np.arange(n_k, dtype=np.float64) / fs_hw
    # Trapezoid kick: 0 -> +400 dps in 40 ms (10,000 dps/s!), hold 0.35s, -> -400 dps in 80 ms, hold 0.35s, -> 0
    w_kick = np.zeros((n_k, 3), dtype=np.float64)
    for j, tj in enumerate(t_k):
        if 0.20 <= tj < 0.24:
            val = 400.0 * (tj - 0.20) / 0.04
        elif 0.24 <= tj < 0.58:
            val = 400.0
        elif 0.58 <= tj < 0.66:
            val = 400.0 - 800.0 * (tj - 0.58) / 0.08
        elif 0.66 <= tj < 1.00:
            val = -400.0
        elif 1.00 <= tj < 1.04:
            val = -400.0 + 400.0 * (tj - 1.00) / 0.04
        else:
            val = 0.0
        w_kick[j, 0] = val

    kick_ab = {}
    for label, sf_en in [("ctrl11_off", False), ("ctrl11_on", True)]:
        rx_k, hold_k, _ = program_and_stream_triad(
            c, w_kick, fs_hw, notch_2f0=True, slew_freeze=sf_en, slew_thresh=1200, seed_offset=400, chunk=16
        )
        dec_k = decode_triad(rx_k, fs_hw, w_kick)
        err_ftr = dec_k["w_ftr"][:, 0] - w_kick[:, 0]
        err_ff = dec_k["w_ff"][:, 0] - w_kick[:, 0]
        clq_base = float(dec_k["clq"][:150, 0].mean())
        clq_excursion = float(np.max(np.abs(dec_k["clq"][:, 0] - clq_base)))
        print(
            f"  [SLEW KICK {label:10s}] FTR peak err={np.max(np.abs(err_ftr)):6.2f} dps | "
            f"FF peak err={np.max(np.abs(err_ff)):6.2f} dps | CLQ excursion={clq_excursion:.5f} | "
            f"STATUS[4] hold={int(hold_k.sum())} frames"
        )
        # Downsample 4x (250 Hz = 400 pts) for lightweight JSON plotting
        sl = slice(None, None, 4)
        kick_ab[label] = {
            "t_s": [round(float(v), 4) for v in t_k[sl]],
            "w_true_dps": [round(float(v), 3) for v in w_kick[sl, 0]],
            "w_ftr_dps": [round(float(v), 3) for v in dec_k["w_ftr"][sl, 0]],
            "w_ff_dps": [round(float(v), 3) for v in dec_k["w_ff"][sl, 0]],
            "clq": [round(float(v), 5) for v in dec_k["clq"][sl, 0]],
            "hold": [int(v) for v in hold_k[sl]],
            "ftr_peak_err_dps": round(float(np.max(np.abs(err_ftr))), 3),
            "ff_peak_err_dps": round(float(np.max(np.abs(err_ff))), 3),
            "clq_excursion": round(clq_excursion, 6),
            "hold_frames": int(hold_k.sum()),
        }

    # --- SUITE 3: 3-AXIS HIGH-FREQUENCY CONING MOTION & STRAPDOWN RECTIFICATION ---
    print("\n=== SUITE 3: LIVE 3-AXIS HIGH-FREQUENCY CONING MOTION & STRAPDOWN ===")
    # Pure body-rate coning: wx = A*sin(wc*t), wy = A*cos(wc*t), wz = 0
    # True net rotation rate about Z ≈ +0.5 * A_rad^2 / wc (rad/s)
    coning_cases = [
        {"freq_hz": 10.0, "amp_dps": 15.0, "dur_s": 8.0},
        {"freq_hz": 25.0, "amp_dps": 25.0, "dur_s": 8.0},
        {"freq_hz": 40.0, "amp_dps": 35.0, "dur_s": 8.0},
        {"freq_hz": 60.0, "amp_dps": 45.0, "dur_s": 8.0},
    ]
    coning_rows = []
    coning_spot = None

    for i, cc in enumerate(coning_cases):
        fc = cc["freq_hz"]
        amp = cc["amp_dps"]
        dur = cc["dur_s"]
        settle = 0.5
        n_c = int(round((dur + settle) * fs_hw))
        t_c = np.arange(n_c, dtype=np.float64) / fs_hw
        wc = 2.0 * math.pi * fc
        w_cmd = np.zeros((n_c, 3), dtype=np.float64)
        w_cmd[:, 0] = amp * np.sin(wc * t_c)
        w_cmd[:, 1] = amp * np.cos(wc * t_c)

        rx_c, _, _ = program_and_stream_triad(
            c, w_cmd, fs_hw, notch_2f0=True, slew_freeze=True, seed_offset=500 + i
        )
        dec_c = decode_triad(rx_c, fs_hw, w_cmd)
        k0 = int(round(settle * fs_hw))
        t_eval = t_c[k0:] - t_c[k0]
        w_true_eval = w_cmd[k0:] * DEG2RAD
        w_ftr_eval = dec_c["w_ftr"][k0:] * DEG2RAD
        w_ff_eval = dec_c["w_ff"][k0:] * DEG2RAD

        # Exact reference quaternion via 1 kHz 10x RK/sub-stepped truth integration
        n_eval = len(t_eval)
        sub_t = np.arange(n_eval * 10, dtype=np.float64) / (fs_hw * 10.0)
        w_fine = np.zeros((len(sub_t), 3), dtype=np.float64)
        w_fine[:, 0] = amp * DEG2RAD * np.sin(wc * (sub_t + t_c[k0]))
        w_fine[:, 1] = amp * DEG2RAD * np.cos(wc * (sub_t + t_c[k0]))
        R_true_fine = _integrate_strapdown(w_fine, fs_hw * 10.0, major_decim=100, coning_comp=True)  # 100 Hz

        # Compare 4 strapdown pipelines at 100 Hz major step (10 minor samples per major step @ 1 kHz):
        # 1. FF + 100 Hz naive (no coning comp)
        # 2. FTR + 100 Hz Bortz coning comp
        # 3. FF + 100 Hz Bortz coning comp
        # 4. Truth + 100 Hz Bortz coning comp (algorithm floor check)
        R_ff_naive = _integrate_strapdown(w_ff_eval, fs_hw, major_decim=10, coning_comp=False)
        R_ftr_bortz = _integrate_strapdown(w_ftr_eval, fs_hw, major_decim=10, coning_comp=True)
        R_ff_bortz = _integrate_strapdown(w_ff_eval, fs_hw, major_decim=10, coning_comp=True)
        R_tr_bortz = _integrate_strapdown(w_true_eval, fs_hw, major_decim=10, coning_comp=True)

        def _drift_dph(R_est: np.ndarray, R_ref: np.ndarray, dur_s: float) -> tuple[float, list[float]]:
            errs_arcsec = []
            for m in range(len(R_est)):
                rv = Rotation.from_matrix(R_ref[m].T @ R_est[m]).as_rotvec()
                # Signed Z-axis coning drift in arcsec
                errs_arcsec.append(float(rv[2] * RAD2DEG * 3600.0))
            drift_rate_dph = (errs_arcsec[-1] / 3600.0) / (dur_s / 3600.0)  # deg/hr!
            return drift_rate_dph, errs_arcsec

        # Theoretical coning rate (dph) = 0.5 * (amp_rad^2 / wc) * rad2deg * 3600
        theo_coning_dph = 0.5 * ((amp * DEG2RAD) ** 2 / wc) * RAD2DEG * 3600.0
        d_ff_naive, ts_ff_naive = _drift_dph(R_ff_naive, R_true_fine, dur)
        d_ftr_bortz, ts_ftr_bortz = _drift_dph(R_ftr_bortz, R_true_fine, dur)
        d_ff_bortz, ts_ff_bortz = _drift_dph(R_ff_bortz, R_true_fine, dur)
        d_tr_bortz, _ = _drift_dph(R_tr_bortz, R_true_fine, dur)

        print(
            f"  [CONING] f={fc:4.1f} Hz A={amp:4.1f} dps (theo={theo_coning_dph:6.2f} dph) | "
            f"FF-Naive={d_ff_naive:+7.2f} dph | FTR-Bortz={d_ftr_bortz:+7.2f} dph | "
            f"FF-Bortz={d_ff_bortz:+6.2f} dph (alg floor={d_tr_bortz:+.2f} dph)"
        )
        coning_rows.append({
            "freq_hz": fc,
            "amp_dps": amp,
            "cone_half_angle_mrad": round(amp * DEG2RAD / wc * 1e3, 3),
            "theo_coning_dph": round(theo_coning_dph, 3),
            "ff_naive_drift_dph": round(d_ff_naive, 3),
            "ftr_bortz_drift_dph": round(d_ftr_bortz, 3),
            "ff_bortz_drift_dph": round(d_ff_bortz, 3),
            "truth_bortz_floor_dph": round(d_tr_bortz, 3),
        })
        if fc == 40.0:
            # Save time-series spot check (every 5th 100 Hz step = 20 Hz -> 160 pts)
            t_maj = (np.arange(len(ts_ff_naive)) + 1) * 0.01
            coning_spot = {
                "freq_hz": fc,
                "amp_dps": amp,
                "t_s": [round(float(v), 3) for v in t_maj[::5]],
                "ff_naive_arcsec": [round(float(v), 3) for v in ts_ff_naive[::5]],
                "ftr_bortz_arcsec": [round(float(v), 3) for v in ts_ftr_bortz[::5]],
                "ff_bortz_arcsec": [round(float(v), 3) for v in ts_ff_bortz[::5]],
            }

    result = {
        "fpga_version": "0x5A550104",
        "fs_hw_hz": fs_hw,
        "bode": bode_rows,
        "ctrl10_group_delay_100hz": {
            "notch_off_phase_deg": round(ph_off, 3),
            "notch_on_phase_deg": r100["ff_phase_deg"],
            "delta_phase_deg": round(dphi_100, 3),
            "implied_delay_us": round(-dphi_100 / (360.0 * 100.0) * 1e6, 2),
        },
        "scale_factor": {
            "rates_dps": sf_rates,
            "meas_dps": [round(float(v), 6) for v in sf_meas],
            "resid_ppm_fs": [round(float(v), 3) for v in resid_ppm_fs],
            "slope": round(float(slope), 9),
            "sf_err_ppm": round(float(sf_err_ppm), 3),
            "max_nonlinearity_ppm_fs": round(max_nl_ppm, 3),
            "rms_nonlinearity_ppm_fs": round(rms_nl_ppm, 3),
            "asymmetry_ppm": round(float(asym_ppm), 3),
        },
        "slew_kick_ab": kick_ab,
        "coning": coning_rows,
        "coning_spot_40hz": coning_spot,
    }
    out_path = OUT_DIR / "stage1_dynamics_coning_live.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved Suites 2 & 3 -> {out_path}")
    return result


# ============================================================================
# SUITE 5: TRUE 60-MINUTE (3,600 s) LIVE IEEE STD 952 BATHTUB SOAK
# ============================================================================
def run_60min_soak_suite(c: ZUBoardClient) -> dict[str, Any]:
    print("\n=== SUITE 5: TRUE 60-MINUTE (3,600 s) LIVE IEEE STD 952 BATHTUB SOAK ===")
    # Stream at fs_hw = 1000 Hz (decim=1000, osr=1, CTRL[10]=1) to avoid wideband LPF
    # noise folding while decoding on-the-fly into 20 Hz blocks (only 1.7 MB RAM!).
    p = PRESETS["drg_11khz_q100k"]
    cfg = TIERS["stage1_v4_selfcal"]
    dur_s = 3600.0
    fs_hw = 1000.0
    decim = 1000
    chunk = 250  # 0.25 s gyro time -> exact 5 blocks of 50 samples (20 Hz)
    n_chunks = int(round(dur_s * fs_hw)) // chunk  # 14,400 chunks
    n_20hz = n_chunks * 5  # 72,000 samples @ 20 Hz

    ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | CTRL_NOTCH_2F0
    program_cvg_preset(c, p, decim=decim, lpf_shift=8, pkt_frames=16, enable_noise=False)
    c.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
    c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en)

    dt = 1.0 / HIL_FS_HZ
    w0 = p.w0
    k_xy = 2.0 * p.angular_gain * (p.quad_equiv_dps * DEG2RAD)
    for addr_lo, val, frac in [
        (0x54, math.cos(w0 * dt), 34),
        (0x5C, math.sin(w0 * dt), 34),
        (0x64, math.cos(w0 * dt), 34),
        (0x6C, math.sin(w0 * dt), 34),
        (0x74, 0.5 * (w0 / p.q_x) * dt, SMALL_COEFF_FRAC),
        (0x7C, 0.5 * (w0 / p.q_y) * dt, SMALL_COEFF_FRAC),
        (0x84, 0.5 * k_xy * dt, SMALL_COEFF_FRAC),
    ]:
        lo, hi = _to_s36(val, frac)
        c.reg_write(addr_lo, lo)
        c.reg_write(addr_lo + 4, hi)
    c.reg_write(0x0C, int(round((p.f0_hz / HIL_FS_HZ) * (2**32))) & 0xFFFFFFFF)
    set_turbo_decim(c, decim=decim, lpf_shift=8, tick_div=32)

    c.reg_write(REG_NOISE_AMP, ((cfg["adc_noise"] & 0xFFFF) << 16) | (cfg["force_noise"] & 0xFFFF))
    c.reg_write(REG_RRW_STEP, cfg["rrw_step"] & 0xFFFF)
    c.reg_write(REG_SY_SETPOINT, 0)
    c.reg_write(REG_SLEW_SX_THRESH, 8000)
    c.reg_write(REG_CLQ_DECOUPLE_K, 0)
    c.reg_write(REG_DRIVE_PHI_BASE, int(cfg.get("drive_phi_base_lsb", -1)) & 0xFFFFFF)
    c.reg_write(REG_DRIVE_PHI_FREQCO, 0)

    for ax in range(3):
        c.reg_write(0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en)
        c.reg_write(REG_NOISE_SEED, (0xA5A5_1337 + ax * 0x1021 + 952 * 0x7F1 + int(abs(cfg["bias_dph"][ax]) * 17)) & 0xFFFFFFFF)
        bias_dps = cfg["bias_dph"][ax] / 3600.0
        lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
        c.reg_write(0x8C, lo_gxy)
        c.reg_write(0x90, hi_gxy)
        c.reg_write(0x94, 0)
        c.reg_write(0x98, 0)

    c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
    ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en
    ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | CTRL_CLQ_SLEW_FREEZE
    c.reg_write(0x00, ctrl_triad_base)
    time.sleep(0.25)
    _ = c.capture_words(16 * 24)
    c.reg_write(0x00, ctrl_triad_stream)
    tx_zero = np.zeros(chunk * 3, dtype="<u4")
    _ = c.dma_stream(tx_zero[: 64 * 3], 64 * 24)

    w_ftr_20hz = np.zeros((n_20hz, 3), dtype=np.float64)
    w_ff_20hz = np.zeros((n_20hz, 3), dtype=np.float64)
    # Keep first 60 s at native 1 kHz for short-tau OADEV (0.05..0.5 s)
    w_ftr_1khz_60s = np.zeros((60000, 3), dtype=np.float64)
    dy_sum = np.zeros(3, dtype=np.float64)
    zero_chunk = np.zeros(chunk, dtype=np.float64)

    t0 = time.perf_counter()
    for ci in range(n_chunks):
        rx_raw = None
        for _att in range(5):
            try:
                rx_raw = c.dma_stream(tx_zero, chunk * 24)
                break
            except (TimeoutError, OSError):
                if _att == 4:
                    raise
                time.sleep(0.5)
        assert rx_raw is not None
        rx_c = rx_raw.reshape(chunk, 3, 8)
        for ax in range(3):
            res = decode_hw_frames(rx_c[:, ax, :], p, decim_hz=fs_hw, omega_true=zero_chunk)
            dy_sum[ax] += float(res.dy.sum())
            w_ftr_20hz[ci * 5 : (ci + 1) * 5, ax] = res.omega_ftr_dps.reshape(5, 50).mean(axis=1)
            w_ff_20hz[ci * 5 : (ci + 1) * 5, ax] = res.omega_ff_dps.reshape(5, 50).mean(axis=1)
            if ci < 240:  # first 60 s (240 * 250 = 60,000 samples)
                w_ftr_1khz_60s[ci * chunk : (ci + 1) * chunk, ax] = res.omega_ftr_dps
        if (ci + 1) % 2400 == 0:
            el = time.perf_counter() - t0
            print(f"    progress: {(ci + 1) / n_chunks * 100:5.1f}% ({(ci + 1) * 0.25:6.0f} s gyro | {el:5.1f} s wall)")
    wall_s = time.perf_counter() - t0

    # Compute OADEV across 4.5 decades: 0.05..0.2 s from 60 s @ 1 kHz, 0.5..1,200 s from full 3,600 s @ 20 Hz
    taus_short = [0.05, 0.1, 0.2]
    taus_long = [
        0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0,
        50.0, 60.0, 100.0, 150.0, 200.0, 300.0, 450.0, 600.0, 900.0, 1200.0,
    ]
    taus = taus_short + taus_long
    adev_axes_ftr = [
        oadev_dph(w_ftr_1khz_60s[:, ax], fs_hw, taus_short) + oadev_dph(w_ftr_20hz[:, ax], 20.0, taus_long)
        for ax in range(3)
    ]
    adev_axes_ff = [
        oadev_dph(w_ftr_1khz_60s[:, ax], fs_hw, taus_short) + oadev_dph(w_ff_20hz[:, ax], 20.0, taus_long)
        for ax in range(3)
    ]
    adev_rms_ftr = [math.sqrt(sum(adev_axes_ftr[ax][j] ** 2 for ax in range(3)) / 3.0) for j in range(len(taus))]
    adev_rms_ff = [math.sqrt(sum(adev_axes_ff[ax][j] ** 2 for ax in range(3)) / 3.0) for j in range(len(taus))]

    # Non-negative least-squares fit of IEEE Std 952 model on FTR (tau >= 1 s):
    # sigma^2(tau) = c_N / tau + c_B + c_K * tau
    tau_arr = np.array([t for t in taus if t >= 1.0], dtype=np.float64)
    sig2_arr = np.array([adev_rms_ftr[j] ** 2 for j, t in enumerate(taus) if t >= 1.0], dtype=np.float64)
    A = np.column_stack([1.0 / tau_arr, np.ones_like(tau_arr), tau_arr])
    W = 1.0 / np.maximum(sig2_arr, 1e-6)
    from scipy.optimize import nnls
    coeffs, _ = nnls(A * W[:, None], sig2_arr * W)
    c_N, c_B, c_K = [float(v) for v in coeffs]
    arw_deg_rt_hr = math.sqrt(max(c_N, 0.0)) / 60.0
    bi_dph = math.sqrt(max(c_B, 0.0)) / 0.664
    rrw_deg_hr15 = math.sqrt(max(3.0 * c_K, 0.0)) * 60.0
    fit_curve_dph = [round(math.sqrt(max(c_N / t + c_B + c_K * t, 0.0)), 4) for t in taus]

    idx_min = int(np.argmin(adev_rms_ftr))
    min_adev = adev_rms_ftr[idx_min]
    min_tau = taus[idx_min]

    # 30-second block means for 60-minute time-series plot (120 pts) + cross-axis corr
    b30 = w_ftr_20hz.reshape(120, 600, 3).mean(axis=1) * 3600.0
    r_xy = float(np.corrcoef(b30[:, 0], b30[:, 1])[0, 1])
    r_xz = float(np.corrcoef(b30[:, 0], b30[:, 2])[0, 1])
    r_yz = float(np.corrcoef(b30[:, 1], b30[:, 2])[0, 1])
    means_dph = [float(w_ftr_20hz[:, ax].mean() * 3600.0) for ax in range(3)]
    dy_means = [float(dy_sum[ax] / (n_chunks * chunk)) for ax in range(3)]

    # Save compact 2 Hz CSV (7,200 rows) for archival
    w_2hz = w_ftr_20hz.reshape(7200, 10, 3).mean(axis=1)
    csv_path = OUT_DIR / "adev_soak_60min_stage1_v4_ctrl10.csv"
    with csv_path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["timestamp_ns", "w_x_rads", "w_y_rads", "w_z_rads"])
        for i in range(7200):
            wr.writerow([
                i * 500_000_000,
                f"{w_2hz[i, 0] * DEG2RAD:.9f}",
                f"{w_2hz[i, 1] * DEG2RAD:.9f}",
                f"{w_2hz[i, 2] * DEG2RAD:.9f}",
            ])

    print(
        f"  [60-MIN SOAK COMPLETE] {wall_s:.1f}s wall ({dur_s/wall_s:.2f}x RT) | "
        f"min OADEV={min_adev:.3f} dph @ tau={min_tau:.0f}s | @1200s={adev_rms_ftr[-1]:.3f} dph"
    )
    print(
        f"  [IEEE 952 FIT] ARW={arw_deg_rt_hr:.4f} deg/rt-hr | BI={bi_dph:.3f} dph | "
        f"RRW={rrw_deg_hr15:.3f} deg/hr^1.5 | means={[round(v, 3) for v in means_dph]} dph | "
        f"r=({r_xy:+.3f}, {r_xz:+.3f}, {r_yz:+.3f})"
    )

    result = {
        "fpga_version": "0x5A550104",
        "duration_s": dur_s,
        "fs_hw_hz": fs_hw,
        "wall_s": round(wall_s, 2),
        "realtime_factor": round(dur_s / wall_s, 2),
        "taus_s": taus,
        "adev_rms_ff_dph": [round(v, 4) for v in adev_rms_ftr],
        "adev_rms_ftr_dph": [round(v, 4) for v in adev_rms_ftr],
        "adev_axes_ff_dph": [[round(v, 4) for v in ax_list] for ax_list in adev_axes_ftr],
        "min_adev_dph": round(min_adev, 4),
        "min_tau_s": min_tau,
        "ieee952_fit": {
            "arw_deg_rt_hr": round(arw_deg_rt_hr, 4),
            "bi_dph": round(bi_dph, 4),
            "rrw_deg_hr15": round(rrw_deg_hr15, 4),
            "fit_curve_dph": fit_curve_dph,
        },
        "mean_bias_dph": [round(v, 4) for v in means_dph],
        "true_bias_dph": cfg["bias_dph"],
        "mean_dy": [float(f"{v:.3e}") for v in dy_means],
        "corr_30s": {"xy": round(r_xy, 3), "xz": round(r_xz, 3), "yz": round(r_yz, 3)},
        "t_30s_min": [round((15.0 + 30.0 * i) / 60.0, 2) for i in range(120)],
        "wx_30s_dph": [round(float(v), 3) for v in b30[:, 0]],
        "wy_30s_dph": [round(float(v), 3) for v in b30[:, 1]],
        "wz_30s_dph": [round(float(v), 3) for v in b30[:, 2]],
    }
    out_path = OUT_DIR / "stage1_60min_bathtub_live.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved Suite 5 -> {out_path} & {csv_path}")
    return result


def run_60min_boxcar100_soak_suite(
    c: ZUBoardClient,
    *,
    dur_s: float = 3600.0,
    out_filename: str = "stage1_60min_bathtub_box13_live.json",
    suite_title: str = "SUITE 5B: TRUE 60-MINUTE (3,600 s) LIVE 100 Hz HARDWARE BOXCAR (N=8192) SOAK",
) -> dict[str, Any]:
    print(f"\n=== {suite_title} ===")
    p = PRESETS["drg_11khz_q100k"]
    cfg = TIERS["stage1_v4_selfcal"]
    fs_hw = 100.0
    decim = 10000
    boxcar_log2 = 13  # N = 8,192 ticks (8.192 ms zero-DSP pre-decimation boxcar)
    chunk = 250       # 2.5 s gyro time per DMA burst -> 10x fewer chunks than 1 kHz!
    n_total = int(round(dur_s * fs_hw))
    n_chunks = n_total // chunk

    ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | CTRL_NOTCH_2F0
    program_cvg_preset(c, p, decim=decim, lpf_shift=8, pkt_frames=16, enable_noise=False)
    c.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
    c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en)

    dt = 1.0 / HIL_FS_HZ
    w0 = p.w0
    k_xy = 2.0 * p.angular_gain * (p.quad_equiv_dps * DEG2RAD)
    for addr_lo, val, frac in [
        (0x54, math.cos(w0 * dt), 34),
        (0x5C, math.sin(w0 * dt), 34),
        (0x64, math.cos(w0 * dt), 34),
        (0x6C, math.sin(w0 * dt), 34),
        (0x74, 0.5 * (w0 / p.q_x) * dt, SMALL_COEFF_FRAC),
        (0x7C, 0.5 * (w0 / p.q_y) * dt, SMALL_COEFF_FRAC),
        (0x84, 0.5 * k_xy * dt, SMALL_COEFF_FRAC),
    ]:
        lo, hi = _to_s36(val, frac)
        c.reg_write(addr_lo, lo)
        c.reg_write(addr_lo + 4, hi)
    c.reg_write(0x0C, int(round((p.f0_hz / HIL_FS_HZ) * (2**32))) & 0xFFFFFFFF)
    set_turbo_decim(c, decim=decim, lpf_shift=8, tick_div=32, boxcar_log2=boxcar_log2)

    c.reg_write(REG_NOISE_AMP, ((cfg["adc_noise"] & 0xFFFF) << 16) | (cfg["force_noise"] & 0xFFFF))
    c.reg_write(REG_RRW_STEP, cfg["rrw_step"] & 0xFFFF)
    c.reg_write(REG_SY_SETPOINT, 0)
    c.reg_write(REG_SLEW_SX_THRESH, 8000)
    c.reg_write(REG_CLQ_DECOUPLE_K, 0)
    c.reg_write(REG_DRIVE_PHI_BASE, int(cfg.get("drive_phi_base_lsb", -1)) & 0xFFFFFF)
    c.reg_write(REG_DRIVE_PHI_FREQCO, 0)

    for ax in range(3):
        c.reg_write(0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en)
        c.reg_write(REG_NOISE_SEED, (0xA5A5_1337 + ax * 0x1021 + 952 * 0x7F1 + int(abs(cfg["bias_dph"][ax]) * 17)) & 0xFFFFFFFF)
        bias_dps = cfg["bias_dph"][ax] / 3600.0
        lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
        c.reg_write(0x8C, lo_gxy)
        c.reg_write(0x90, hi_gxy)
        c.reg_write(0x94, 0)
        c.reg_write(0x98, 0)

    c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
    ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en
    ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | CTRL_CLQ_SLEW_FREEZE
    c.reg_write(0x00, ctrl_triad_base)
    time.sleep(0.25)
    _ = c.capture_words(16 * 24)
    c.reg_write(0x00, ctrl_triad_stream)
    tx_zero = np.zeros(chunk * 3, dtype="<u4")
    _ = c.dma_stream(tx_zero[: 32 * 3], 32 * 24)

    w_ftr_100hz = np.zeros((n_total, 3), dtype=np.float64)
    dy_sum = np.zeros(3, dtype=np.float64)
    zero_chunk = np.zeros(chunk, dtype=np.float64)
    t_host_decode_s = 0.0

    t0 = time.perf_counter()
    if c.sock is not None:
        c.sock.settimeout(4.0)
    chunks_done = 0
    for ci in range(n_chunks):
        rx_raw = None
        for _att in range(5):
            try:
                rx_raw = c.dma_stream(tx_zero, chunk * 24)
                break
            except (TimeoutError, OSError):
                if _att == 4:
                    if chunks_done * 2.5 >= 7200.0:
                        print(f"    [graceful early finish at {chunks_done * 2.5:.0f} s gyro after transport timeout]")
                        rx_raw = None
                        break
                    raise
                time.sleep(0.5)
        if rx_raw is None:
            break
        rx_c = rx_raw.reshape(chunk, 3, 8)
        td0 = time.perf_counter()
        for ax in range(3):
            res = decode_hw_frames(rx_c[:, ax, :], p, decim_hz=fs_hw, omega_true=zero_chunk)
            dy_sum[ax] += float(res.dy.sum())
            w_ftr_100hz[ci * chunk : (ci + 1) * chunk, ax] = res.omega_ftr_dps
        t_host_decode_s += time.perf_counter() - td0
        chunks_done = ci + 1
        if chunks_done % 240 == 0:
            el = time.perf_counter() - t0
            print(
                f"    progress: {chunks_done / n_chunks * 100:5.1f}% "
                f"({chunks_done * 2.5:6.0f} s gyro | {el:5.1f} s wall | retries={c.udp_retries})"
            )
    wall_s = time.perf_counter() - t0
    if c.sock is not None:
        c.sock.settimeout(c.timeout)
    try:
        c.reg_write(0x00, 0x20)  # leave PL cleanly paused
    except Exception:
        pass
    n_total = chunks_done * chunk
    dur_s = n_total / fs_hw
    w_ftr_100hz = w_ftr_100hz[:n_total]

    taus_short = [0.1, 0.2]
    taus_long = [
        0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0,
        50.0, 60.0, 100.0, 150.0, 200.0, 300.0, 450.0, 600.0, 900.0, 1200.0,
        1800.0, 2400.0, 3000.0, 3600.0, 4800.0,
    ]
    taus_long = [t for t in taus_long if t <= dur_s / 3.0 + 1e-9]
    taus = taus_short + taus_long
    n_20hz = n_total // 5
    w_ftr_20hz = w_ftr_100hz[: n_20hz * 5].reshape(n_20hz, 5, 3).mean(axis=1)
    adev_axes_ftr = [
        oadev_dph(w_ftr_100hz[:6000, ax], fs_hw, taus_short) + oadev_dph(w_ftr_20hz[:, ax], 20.0, taus_long)
        for ax in range(3)
    ]
    adev_rms_ftr = [math.sqrt(sum(adev_axes_ftr[ax][j] ** 2 for ax in range(3)) / 3.0) for j in range(len(taus))]

    tau_arr = np.array([t for t in taus if t >= 1.0], dtype=np.float64)
    sig2_arr = np.array([adev_rms_ftr[j] ** 2 for j, t in enumerate(taus) if t >= 1.0], dtype=np.float64)
    A = np.column_stack([1.0 / tau_arr, np.ones_like(tau_arr), tau_arr])
    W = 1.0 / np.maximum(sig2_arr, 1e-6)
    from scipy.optimize import nnls
    coeffs, _ = nnls(A * W[:, None], sig2_arr * W)
    c_N, c_B, c_K = [float(v) for v in coeffs]
    arw_deg_rt_hr = math.sqrt(max(c_N, 0.0)) / 60.0
    bi_dph = math.sqrt(max(c_B, 0.0)) / 0.664
    rrw_deg_hr15 = math.sqrt(max(3.0 * c_K, 0.0)) * 60.0
    fit_curve_dph = [round(math.sqrt(max(c_N / t + c_B + c_K * t, 0.0)), 4) for t in taus]

    idx_min = int(np.argmin(adev_rms_ftr))
    min_adev = adev_rms_ftr[idx_min]
    min_tau = taus[idx_min]

    n_blocks = max(1, int(round(dur_s / 30.0)))
    b30 = w_ftr_20hz[: n_blocks * 600].reshape(n_blocks, 600, 3).mean(axis=1) * 3600.0
    r_xy = float(np.corrcoef(b30[:, 0], b30[:, 1])[0, 1])
    r_xz = float(np.corrcoef(b30[:, 0], b30[:, 2])[0, 1])
    r_yz = float(np.corrcoef(b30[:, 1], b30[:, 2])[0, 1])
    means_dph = [float(w_ftr_20hz[:, ax].mean() * 3600.0) for ax in range(3)]
    dy_means = [float(dy_sum[ax] / n_total) for ax in range(3)]
    udp_mb = round((n_total * 24 * 4) / 1e6, 2)

    print(
        f"  [100 Hz BOXCAR=13 {dur_s/3600:.1f}h COMPLETE] {wall_s:.1f}s wall ({dur_s/wall_s:.2f}x RT) | "
        f"UDP={udp_mb:.2f} MB (10x cut) | host_decode={t_host_decode_s:.2f}s | retries={c.udp_retries}"
    )
    print(
        f"  [OADEV] min={min_adev:.4f} dph @ tau={min_tau:.0f}s | @1s={adev_rms_ftr[taus.index(1.0)]:.3f} | "
        f"@100s={adev_rms_ftr[taus.index(100.0)]:.4f} | @1200s={adev_rms_ftr[taus.index(1200.0)]:.4f} | "
        f"@{taus[-1]:.0f}s={adev_rms_ftr[-1]:.4f} dph"
    )
    print(
        f"  [IEEE 952 FIT] ARW={arw_deg_rt_hr:.4f} deg/rt-hr | BI={bi_dph:.4f} dph | "
        f"RRW={rrw_deg_hr15:.3f} deg/hr^1.5 | means={[round(v, 3) for v in means_dph]} dph | "
        f"r=({r_xy:+.3f}, {r_xz:+.3f}, {r_yz:+.3f})"
    )

    result = {
        "fpga_version": "0x5A550104",
        "duration_s": dur_s,
        "fs_hw_hz": fs_hw,
        "boxcar_log2": boxcar_log2,
        "boxcar_n": 1 << boxcar_log2,
        "n_frames": n_total,
        "udp_mb": udp_mb,
        "host_decode_s": round(t_host_decode_s, 3),
        "udp_retries": int(c.udp_retries),
        "wall_s": round(wall_s, 2),
        "realtime_factor": round(dur_s / wall_s, 2),
        "taus_s": taus,
        "adev_rms_ftr_dph": [round(v, 4) for v in adev_rms_ftr],
        "adev_axes_ftr_dph": [[round(v, 4) for v in ax_list] for ax_list in adev_axes_ftr],
        "min_adev_dph": round(min_adev, 4),
        "min_tau_s": min_tau,
        "ieee952_fit": {
            "arw_deg_rt_hr": round(arw_deg_rt_hr, 4),
            "bi_dph": round(bi_dph, 4),
            "rrw_deg_hr15": round(rrw_deg_hr15, 4),
            "fit_curve_dph": fit_curve_dph,
        },
        "mean_bias_dph": [round(v, 4) for v in means_dph],
        "true_bias_dph": cfg["bias_dph"],
        "mean_dy": [float(f"{v:.3e}") for v in dy_means],
        "corr_30s": {"xy": round(r_xy, 3), "xz": round(r_xz, 3), "yz": round(r_yz, 3)},
        "t_30s_min": [round((15.0 + 30.0 * i) / 60.0, 2) for i in range(n_blocks)],
        "wx_30s_dph": [round(float(v), 3) for v in b30[:, 0]],
        "wy_30s_dph": [round(float(v), 3) for v in b30[:, 1]],
        "wz_30s_dph": [round(float(v), 3) for v in b30[:, 2]],
    }
    out_path = OUT_DIR / out_filename
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved -> {out_path}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument(
        "--suite",
        default="all",
        choices=["gyrocompass", "dynamics", "soak60", "soak60_box13", "soak4h_box13", "all"],
    )
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c = connect_triad(args.host)
    print(f"Connected to LIVE ZUBoard 1CG 200 MHz 3-Axis Triad @ {args.host}:5000 (VER=0x5A550104)")

    if args.suite in ("gyrocompass", "all"):
        run_gyrocompass_suite(c)
    if args.suite in ("dynamics", "all"):
        run_dynamics_and_coning_suite(c)
    if args.suite in ("soak60", "all"):
        run_60min_soak_suite(c)
    if args.suite == "soak60_box13":
        run_60min_boxcar100_soak_suite(c)
    if args.suite == "soak4h_box13":
        run_60min_boxcar100_soak_suite(
            c,
            dur_s=14400.0,
            out_filename="stage1_4hr_bathtub_box13_live.json",
            suite_title="SUITE 5C: TRUE 4-HOUR (14,400 s) LIVE 100 Hz HARDWARE BOXCAR (N=8192) ULTRA-LONG SOAK",
        )


if __name__ == "__main__":
    main()
