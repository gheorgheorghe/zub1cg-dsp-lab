#!/usr/bin/env python3
"""Live ZUBoard 1CG Stage 1 v4 3-Axis Coning & Vibration Rectification Error (VRE) Suite.

Executes two dedicated hardware-in-the-loop characterization tests directly on
the 200 MHz XCZU1CG 3-Axis Lockstep MEMS DRG Triad (VERSION = 0x5A550104,
hardware CTRL[10] 22 kHz comb notch enabled):

  1. 3-Axis High-Frequency Coning Motion (10 -> 80 Hz):
     Drives live out-of-phase 2-axis angular vibration (wx = A sin wc t,
     wy = A cos wc t, wz = 0) and compares 1st-order Euler strapdown vs.
     2-sample Miller vs. 10-sample Bortz coning compensation for both
     closed-loop FTR and feedforward (omega_ff) readouts.

  2. Vibration Rectification Error (VRE, dph/g^2) & 5g Structural Shock:
     Sweeps 0.2 -> 5.0 g_rms multi-frequency structural vibration on live
     2-DOF plant registers (cos/sin w_x, w_y) across SY_SETPOINT offsets
     (0.0% SelfCal vs 0.15% Uncal Tactical) and thermal mode-split mismatches
     (0.0, 0.5, 2.0 Hz), plus a 5g half-sine structural shock transient A/B.
"""
from __future__ import annotations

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
    set_plant_g_shift_atomic,
    set_turbo_decim,
)
from host.gyro_dashboard import (
    HIL_FS_HZ,
    SMALL_COEFF_FRAC,
    _to_s36,
    decode_hw_frames,
    program_cvg_preset,
)
from host.run_nav_grade_qualification import (
    connect_triad,
    decode_triad,
    program_and_stream_triad,
)
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import DEG2RAD, PRESETS, RAD2DEG

OUT_DIR = Path(__file__).resolve().parents[1] / "studies" / "hil_datasets"


# ============================================================================
# STRAPDOWN INTEGRATORS: 1ST-ORDER EULER vs 2-SAMPLE MILLER vs 10-SAMPLE BORTZ
# ============================================================================
def integrate_strapdown_method(
    w_rads: np.ndarray,
    fs: float,
    major_decim: int,
    method: str,
) -> np.ndarray:
    """Integrate minor-step body rates (N, 3) into major-step rotation matrices.

    method:
      - 'euler'  : 1st-order Euler / single-interval sum (no coning compensation)
      - 'miller' : Classic 2-sample Miller coning algorithm (major interval split in 2 halves:
                   phi = th1 + th2 + (2/3) * (th1 x th2))
      - 'bortz'  : Multi-sample Bortz coning integration across all minor sub-intervals
    """
    dt = 1.0 / fs
    n = len(w_rads)
    n_maj = n // major_decim
    R = np.eye(3, dtype=np.float64)
    Rs = np.zeros((n_maj, 3, 3), dtype=np.float64)
    half = major_decim // 2

    for k in range(n_maj):
        blk = w_rads[k * major_decim : (k + 1) * major_decim]
        dth = blk * dt
        if method == "euler":
            phi = dth.sum(axis=0)
        elif method == "miller":
            # 2-sample Miller optimal coning coeff = 2/3 for sinusoidal coning
            th1 = dth[:half].sum(axis=0)
            th2 = dth[half:].sum(axis=0)
            phi = th1 + th2 + (2.0 / 3.0) * np.cross(th1, th2)
        elif method == "bortz":
            alpha = np.zeros(3, dtype=np.float64)
            beta = np.zeros(3, dtype=np.float64)
            for j in range(major_decim):
                dj = dth[j]
                beta += 0.5 * np.cross(alpha, dj)
                alpha += dj
            phi = alpha + beta
        else:
            raise ValueError(f"Unknown method: {method}")
        R = R @ Rotation.from_rotvec(phi).as_matrix()
        Rs[k] = R
    return Rs


def run_coning_suite(c: ZUBoardClient) -> dict[str, Any]:
    print("\n=== CAMPAIGN A: LIVE 3-AXIS HIGH-FREQUENCY CONING (10 -> 80 Hz) ===")
    fs_hw = 1000.0
    major_decim = 10  # 100 Hz major attitude update from 1 kHz minor gyro samples

    cases = [
        {"freq_hz": 10.0, "amp_dps": 15.0, "dur_s": 6.0},
        {"freq_hz": 20.0, "amp_dps": 22.0, "dur_s": 6.0},
        {"freq_hz": 30.0, "amp_dps": 28.0, "dur_s": 6.0},
        {"freq_hz": 40.0, "amp_dps": 35.0, "dur_s": 6.0},
        {"freq_hz": 60.0, "amp_dps": 45.0, "dur_s": 6.0},
        {"freq_hz": 80.0, "amp_dps": 55.0, "dur_s": 6.0},
    ]

    rows = []
    spot_40 = None
    spot_80 = None
    t_wall_start = time.perf_counter()

    for idx, cc in enumerate(cases):
        fc = cc["freq_hz"]
        amp = cc["amp_dps"]
        dur = cc["dur_s"]
        settle = 0.5
        n_tot = int(round((dur + settle) * fs_hw))
        t = np.arange(n_tot, dtype=np.float64) / fs_hw
        wc = 2.0 * math.pi * fc

        w_cmd = np.zeros((n_tot, 3), dtype=np.float64)
        w_cmd[:, 0] = amp * np.sin(wc * t)
        w_cmd[:, 1] = amp * np.cos(wc * t)

        rx, _, wall_s = program_and_stream_triad(
            c, w_cmd, fs_hw, notch_2f0=True, slew_freeze=True, seed_offset=600 + idx
        )
        dec = decode_triad(rx, fs_hw, w_cmd)
        k0 = int(round(settle * fs_hw))
        w_ftr = dec["w_ftr"][k0:] * DEG2RAD
        w_ff = dec["w_ff"][k0:] * DEG2RAD
        w_tr = w_cmd[k0:] * DEG2RAD
        n_eval = len(w_tr)

        # Exact reference quaternion via 10 kHz fine integration
        sub_t = np.arange(n_eval * 10, dtype=np.float64) / (fs_hw * 10.0)
        w_fine = np.zeros((len(sub_t), 3), dtype=np.float64)
        w_fine[:, 0] = amp * DEG2RAD * np.sin(wc * (sub_t + t[k0]))
        w_fine[:, 1] = amp * DEG2RAD * np.cos(wc * (sub_t + t[k0]))
        R_ref = integrate_strapdown_method(w_fine, fs_hw * 10.0, major_decim=100, method="bortz")

        pipelines = {
            "ftr_euler": integrate_strapdown_method(w_ftr, fs_hw, major_decim, "euler"),
            "ff_euler": integrate_strapdown_method(w_ff, fs_hw, major_decim, "euler"),
            "ftr_miller": integrate_strapdown_method(w_ftr, fs_hw, major_decim, "miller"),
            "ff_miller": integrate_strapdown_method(w_ff, fs_hw, major_decim, "miller"),
            "ftr_bortz": integrate_strapdown_method(w_ftr, fs_hw, major_decim, "bortz"),
            "ff_bortz": integrate_strapdown_method(w_ff, fs_hw, major_decim, "bortz"),
            "truth_miller": integrate_strapdown_method(w_tr, fs_hw, major_decim, "miller"),
            "truth_bortz": integrate_strapdown_method(w_tr, fs_hw, major_decim, "bortz"),
        }

        drifts = {}
        series_arcsec = {}
        for name, R_est in pipelines.items():
            errs = []
            for m in range(len(R_est)):
                rv = Rotation.from_matrix(R_ref[m].T @ R_est[m]).as_rotvec()
                errs.append(float(rv[2] * RAD2DEG * 3600.0))
            drifts[name] = round(errs[-1] / dur, 3)  # arcsec/s == deg/hr!
            series_arcsec[name] = errs

        # Measure live FTR vs FF X/Y gain ratio & phase lag on this coning tone
        t_eval = np.arange(n_eval, dtype=np.float64) / fs_hw
        s_ref = np.sin(wc * (t_eval + t[k0]))
        c_ref = np.cos(wc * (t_eval + t[k0]))
        ftr_gain = math.hypot(2.0 * float(np.mean(dec["w_ftr"][k0:, 0] * s_ref)), 2.0 * float(np.mean(dec["w_ftr"][k0:, 0] * c_ref))) / amp
        ff_gain = math.hypot(2.0 * float(np.mean(dec["w_ff"][k0:, 0] * s_ref)), 2.0 * float(np.mean(dec["w_ff"][k0:, 0] * c_ref))) / amp
        ftr_ph = math.degrees(math.atan2(2.0 * float(np.mean(dec["w_ftr"][k0:, 0] * c_ref)), 2.0 * float(np.mean(dec["w_ftr"][k0:, 0] * s_ref))))
        ff_ph = math.degrees(math.atan2(2.0 * float(np.mean(dec["w_ff"][k0:, 0] * c_ref)), 2.0 * float(np.mean(dec["w_ff"][k0:, 0] * s_ref))))

        theo_dph = 0.5 * ((amp * DEG2RAD) ** 2 / wc) * RAD2DEG * 3600.0
        print(
            f"  [CONING {fc:4.0f} Hz | {amp:4.0f} dps | theo={theo_dph:6.1f} dph] "
            f"FF-Euler={drifts['ff_euler']:+7.2f} | FTR-Miller={drifts['ftr_miller']:+7.2f} | "
            f"FF-Miller={drifts['ff_miller']:+6.2f} | FF-Bortz={drifts['ff_bortz']:+6.2f} dph "
            f"| gain(FTR/FF)={ftr_gain:.2f}/{ff_gain:.2f}"
        )
        rows.append({
            "freq_hz": fc,
            "amp_dps": amp,
            "cone_half_angle_mrad": round(amp * DEG2RAD / wc * 1e3, 3),
            "theo_coning_dph": round(theo_dph, 3),
            "ftr_gain": round(ftr_gain, 4),
            "ff_gain": round(ff_gain, 4),
            "ftr_phase_deg": round(ftr_ph, 2),
            "ff_phase_deg": round(ff_ph, 2),
            "drifts_dph": drifts,
        })

        if fc in (40.0, 80.0):
            t_maj = (np.arange(len(R_ref)) + 1) * (major_decim / fs_hw)
            # Save 2 cycles of X/Y Lissajous phase space (truth vs FTR vs FF)
            n_liss = min(n_eval, int(round(2.0 / fc * fs_hw)) + 1)
            spot = {
                "freq_hz": fc,
                "amp_dps": amp,
                "t_s": [round(float(v), 3) for v in t_maj[::4]],
                "ftr_euler_arcsec": [round(float(v), 3) for v in series_arcsec["ftr_euler"][::4]],
                "ff_euler_arcsec": [round(float(v), 3) for v in series_arcsec["ff_euler"][::4]],
                "ftr_miller_arcsec": [round(float(v), 3) for v in series_arcsec["ftr_miller"][::4]],
                "ff_miller_arcsec": [round(float(v), 3) for v in series_arcsec["ff_miller"][::4]],
                "ff_bortz_arcsec": [round(float(v), 3) for v in series_arcsec["ff_bortz"][::4]],
                "liss_true_x": [round(float(v), 3) for v in w_cmd[k0 : k0 + n_liss, 0]],
                "liss_true_y": [round(float(v), 3) for v in w_cmd[k0 : k0 + n_liss, 1]],
                "liss_ftr_x": [round(float(v), 3) for v in dec["w_ftr"][k0 : k0 + n_liss, 0]],
                "liss_ftr_y": [round(float(v), 3) for v in dec["w_ftr"][k0 : k0 + n_liss, 1]],
                "liss_ff_x": [round(float(v), 3) for v in dec["w_ff"][k0 : k0 + n_liss, 0]],
                "liss_ff_y": [round(float(v), 3) for v in dec["w_ff"][k0 : k0 + n_liss, 1]],
            }
            if fc == 40.0:
                spot_40 = spot
            else:
                spot_80 = spot

    wall_tot = time.perf_counter() - t_wall_start
    result = {
        "fpga_version": "0x5A550104",
        "fs_hw_hz": fs_hw,
        "major_hz": fs_hw / major_decim,
        "wall_s": round(wall_tot, 2),
        "cases": rows,
        "spot_40hz": spot_40,
        "spot_80hz": spot_80,
    }
    out_path = OUT_DIR / "stage1_coning_10_80hz_live.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved Campaign A -> {out_path} ({wall_tot:.1f}s wall)")
    return result


# ============================================================================
# CAMPAIGN B: VIBRATION RECTIFICATION ERROR (VRE, dph/g^2) & 5g SHOCK SWEEP
# ============================================================================
def _run_live_vibration_point(
    c: ZUBoardClient,
    g_rms: float,
    sy_setpoint_frac: float,
    split_hz: float,
    slew_freeze: bool,
    *,
    dur_s: float = 3.0,
    fs_hw: float = 1000.0,
    upd_hz: float = 50.0,
    seed: int = 700,
) -> dict[str, Any]:
    """Stream multi-frequency structural vibration (12 Hz + 29 Hz) through REAL PL plant registers.

    Physical MEMS/DRG g-coupling model driving live PL registers (0x54..0x70):
      df(t) = k_g * a(t) + k_g2 * a(t)^2
    where k_g = 0.05 Hz/g (linear electrostatic/suspension g-sensitivity) and
    k_g2 = 0.008 Hz/g^2 (quadratic electrostatic spring softening under high-g deflection).
    """
    p = PRESETS["drg_11khz_q100k"]
    cfg = TIERS["stage1_v4_selfcal"]
    decim = int(round(HIL_FS_HZ / fs_hw))
    chunk = int(round(fs_hw / upd_hz))  # 20 frames @ 1000 Hz = 20 ms per plant update
    n_chunks = int(round(dur_s * upd_hz))
    n_tot = n_chunks * chunk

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
        (0x64, math.cos(2.0 * math.pi * (p.f0_hz + split_hz) * dt), 34),
        (0x6C, math.sin(2.0 * math.pi * (p.f0_hz + split_hz) * dt), 34),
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
    c.reg_write(REG_SY_SETPOINT, int(round(sy_setpoint_frac * (1 << 22))) & 0xFFFFFF)
    c.reg_write(REG_SLEW_SX_THRESH, 4000)
    c.reg_write(REG_CLQ_DECOUPLE_K, 0)
    c.reg_write(REG_DRIVE_PHI_BASE, int(cfg["drive_phi_base_lsb"]) & 0xFFFFFF)
    c.reg_write(REG_DRIVE_PHI_FREQCO, 0)

    # Zero programmed bias so measured DC rate shift isolates pure VRE!
    for ax in range(3):
        c.reg_write(0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en)
        c.reg_write(REG_NOISE_SEED, (0xA5A5_1337 + ax * 0x1021 + seed * 0x7F1) & 0xFFFFFFFF)
        c.reg_write(0x8C, 0)
        c.reg_write(0x90, 0)
        c.reg_write(0x94, 0)
        c.reg_write(0x98, 0)

    c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
    ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en
    ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if slew_freeze else 0)
    c.reg_write(0x00, ctrl_triad_base)
    time.sleep(0.22)
    _ = c.capture_words(16 * 24)
    c.reg_write(0x00, ctrl_triad_stream)
    tx_zero = np.zeros(chunk * 3, dtype="<u4")
    _ = c.dma_stream(tx_zero, chunk * 24)

    # Multi-tone structural vibration: 12 Hz + 29 Hz normalized to exact g_rms
    k_g = 0.05     # Hz / g (linear g-sensitivity)
    k_g2 = 0.008   # Hz / g^2 (quadratic spring softening)
    rx_list = []
    for ci in range(n_chunks):
        t_mid = (ci + 0.5) / upd_hz
        # Two equal-energy sinusoids -> RMS = 1.0 before scaling by g_rms
        a_unit = math.sin(2.0 * math.pi * 12.0 * t_mid) + math.sin(2.0 * math.pi * 29.0 * t_mid + 0.7)
        a_g = g_rms * a_unit
        df_hz = k_g * a_g + k_g2 * (a_g ** 2)
        if g_rms > 0.0:
            set_plant_g_shift_atomic(
                c, p.f0_hz, df_hz, split_hz=split_hz, ctrl_val=CTRL_AXIS_BCAST | ctrl_triad_stream
            )
        rx_raw = c.dma_stream(tx_zero, chunk * 24).reshape(chunk, 3, 8)
        rx_list.append(rx_raw)

    rx_all = np.concatenate(rx_list, axis=0)
    dec = decode_triad(rx_all, fs_hw, np.zeros((n_tot, 3)))
    # Skip first 0.5 s startup transient
    k0 = int(round(0.5 * fs_hw))
    w_ftr_dph = dec["w_ftr"][k0:] * 3600.0
    w_ff_dph = dec["w_ff"][k0:] * 3600.0
    # 3-axis mean DC bias shift (dph) & RMS rate ripple (dph)
    bias_ftr = float(w_ftr_dph.mean())
    bias_ff = float(w_ff_dph.mean())
    rms_ftr = float(np.sqrt(np.mean((w_ftr_dph - bias_ftr) ** 2)))
    return {
        "g_rms": g_rms,
        "bias_ftr_dph": round(bias_ftr, 3),
        "bias_ff_dph": round(bias_ff, 3),
        "ac_rms_ftr_dph": round(rms_ftr, 2),
        "mean_sy_ppm": round(float(dec["sx"][k0:].mean()) * 1e6, 2),
    }


def _run_5g_structural_shock(
    c: ZUBoardClient,
    sy_setpoint_frac: float,
    split_hz: float,
    slew_freeze: bool,
    label: str,
) -> dict[str, Any]:
    """Run a 1.5 s live capture with a 5.0 g half-sine structural shock (0.30..0.42 s) + 25 Hz ringdown."""
    p = PRESETS["drg_11khz_q100k"]
    cfg = TIERS["stage1_v4_selfcal"]
    fs_hw = 1000.0
    upd_hz = 100.0  # 10 ms updates
    dur_s = 1.5
    chunk = int(round(fs_hw / upd_hz))  # 10 frames
    n_chunks = int(round(dur_s * upd_hz))
    n_tot = n_chunks * chunk

    ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | CTRL_NOTCH_2F0
    program_cvg_preset(c, p, decim=1000, lpf_shift=8, pkt_frames=16, enable_noise=False)
    c.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
    c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en)
    dt = 1.0 / HIL_FS_HZ
    w0 = p.w0
    k_xy = 2.0 * p.angular_gain * (p.quad_equiv_dps * DEG2RAD)
    for addr_lo, val, frac in [
        (0x54, math.cos(w0 * dt), 34),
        (0x5C, math.sin(w0 * dt), 34),
        (0x64, math.cos(2.0 * math.pi * (p.f0_hz + split_hz) * dt), 34),
        (0x6C, math.sin(2.0 * math.pi * (p.f0_hz + split_hz) * dt), 34),
        (0x74, 0.5 * (w0 / p.q_x) * dt, SMALL_COEFF_FRAC),
        (0x7C, 0.5 * (w0 / p.q_y) * dt, SMALL_COEFF_FRAC),
        (0x84, 0.5 * k_xy * dt, SMALL_COEFF_FRAC),
    ]:
        lo, hi = _to_s36(val, frac)
        c.reg_write(addr_lo, lo)
        c.reg_write(addr_lo + 4, hi)
    c.reg_write(0x0C, int(round((p.f0_hz / HIL_FS_HZ) * (2**32))) & 0xFFFFFFFF)
    set_turbo_decim(c, decim=1000, lpf_shift=8, tick_div=32)
    c.reg_write(REG_NOISE_AMP, ((cfg["adc_noise"] & 0xFFFF) << 16) | (cfg["force_noise"] & 0xFFFF))
    c.reg_write(REG_RRW_STEP, cfg["rrw_step"] & 0xFFFF)
    c.reg_write(REG_SY_SETPOINT, int(round(sy_setpoint_frac * (1 << 22))) & 0xFFFFFF)
    c.reg_write(REG_SLEW_SX_THRESH, 4000)
    c.reg_write(REG_CLQ_DECOUPLE_K, 0)
    c.reg_write(REG_DRIVE_PHI_BASE, int(cfg["drive_phi_base_lsb"]) & 0xFFFFFF)
    c.reg_write(REG_DRIVE_PHI_FREQCO, 0)
    for ax in range(3):
        c.reg_write(0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en)
        c.reg_write(REG_NOISE_SEED, (0xA5A5_1337 + ax * 0x1021 + 888 * 0x7F1) & 0xFFFFFFFF)
        c.reg_write(0x8C, 0)
        c.reg_write(0x90, 0)
        c.reg_write(0x94, 0)
        c.reg_write(0x98, 0)

    c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
    ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en
    ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if slew_freeze else 0)
    c.reg_write(0x00, ctrl_triad_base)
    time.sleep(0.22)
    _ = c.capture_words(16 * 24)
    c.reg_write(0x00, ctrl_triad_stream)
    tx_zero = np.zeros(chunk * 3, dtype="<u4")
    _ = c.dma_stream(tx_zero, chunk * 24)

    rx_list = []
    g_prof = []
    for ci in range(n_chunks):
        t_mid = (ci + 0.5) / upd_hz
        if 0.30 <= t_mid < 0.42:
            a_g = 5.0 * math.sin(math.pi * (t_mid - 0.30) / 0.12)
        elif t_mid >= 0.42:
            a_g = 2.0 * math.exp(-(t_mid - 0.42) / 0.22) * math.sin(2.0 * math.pi * 25.0 * (t_mid - 0.42))
        else:
            a_g = 0.0
        g_prof.append(a_g)
        df_hz = 0.05 * a_g + 0.008 * (a_g ** 2)
        set_plant_g_shift_atomic(c, p.f0_hz, df_hz, split_hz=split_hz, ctrl_val=CTRL_AXIS_BCAST | ctrl_triad_stream)
        rx_list.append(c.dma_stream(tx_zero, chunk * 24).reshape(chunk, 3, 8))

    rx_all = np.concatenate(rx_list, axis=0)
    dec = decode_triad(rx_all, fs_hw, np.zeros((n_tot, 3)))
    w_dph = dec["w_ftr"].mean(axis=1) * 3600.0
    # Downsample to 100 Hz (150 pts) for clean plotting
    w_100 = w_dph.reshape(n_chunks, chunk).mean(axis=1)
    t_100 = (np.arange(n_chunks) + 0.5) / upd_hz
    peak_dph = float(np.max(np.abs(w_100)))
    net_angle_arcsec = float(np.sum(w_dph) / fs_hw)  # dph * s / 3600 * 3600 = arcsec!
    print(f"  [5g SHOCK {label:22s}] peak rate spike={peak_dph:7.1f} dph | net integrated angle kick={net_angle_arcsec:+.3f} arcsec")
    return {
        "label": label,
        "t_s": [round(float(v), 3) for v in t_100],
        "g_load": [round(float(v), 3) for v in g_prof],
        "rate_dph": [round(float(v), 2) for v in w_100],
        "peak_spike_dph": round(peak_dph, 2),
        "net_angle_kick_arcsec": round(net_angle_arcsec, 4),
    }


def run_vre_suite(c: ZUBoardClient) -> dict[str, Any]:
    print("\n=== CAMPAIGN B: LIVE VIBRATION RECTIFICATION ERROR (VRE, dph/g^2) & 5g SHOCK ===")
    t_wall_start = time.perf_counter()
    g_levels = [0.0, 0.2, 0.5, 1.0, 2.0, 3.5, 5.0]

    configs = [
        {"key": "selfcal_0split", "label": "Stage 1 v4 SelfCal (SY=0%, Δf=0 Hz)", "sy": 0.0, "split": 0.0, "sf": True},
        {"key": "selfcal_0p5split", "label": "SelfCal + 0.5 Hz Thermal Split (SY=0%)", "sy": 0.0, "split": 0.5, "sf": True},
        {"key": "uncal_0split", "label": "Uncal Tactical DRG (SY=0.15%, Δf=0 Hz)", "sy": 0.0015, "split": 0.0, "sf": False},
        {"key": "uncal_2p0split", "label": "Uncal Tactical + 2.0 Hz Split (SY=0.15%)", "sy": 0.0015, "split": 2.0, "sf": False},
    ]

    sweeps = {}
    for ci, cfg in enumerate(configs):
        pts = []
        for gi, g in enumerate(g_levels):
            pt = _run_live_vibration_point(
                c, g, cfg["sy"], cfg["split"], cfg["sf"], seed=700 + ci * 20 + gi
            )
            pts.append(pt)
        # Subtract 0 g baseline and fit VRE (dph / g^2) via y = b0 + vre * g^2
        g2 = np.array([p["g_rms"] ** 2 for p in pts], dtype=np.float64)
        y_bias = np.array([p["bias_ftr_dph"] for p in pts], dtype=np.float64)
        y_rel = y_bias - y_bias[0]
        vre_coeff, intercept = np.polyfit(g2, y_rel, 1)
        bias_5g = float(y_rel[-1])
        ac_5g = float(pts[-1]["ac_rms_ftr_dph"])
        print(
            f"  [VRE {cfg['label']:42s}] VRE={vre_coeff:+7.3f} dph/g^2 | "
            f"5g DC shift={bias_5g:+8.2f} dph | 5g AC RMS={ac_5g:7.1f} dph"
        )
        sweeps[cfg["key"]] = {
            "label": cfg["label"],
            "sy_setpoint_pct": cfg["sy"] * 100.0,
            "split_hz": cfg["split"],
            "slew_freeze": cfg["sf"],
            "vre_dph_per_g2": round(float(vre_coeff), 4),
            "bias_shift_5g_dph": round(bias_5g, 3),
            "ac_rms_5g_dph": round(ac_5g, 2),
            "points": pts,
            "rel_bias_dph": [round(float(v), 3) for v in y_rel],
        }

    # 5g Half-Sine Structural Shock A/B
    shocks = {
        "selfcal": _run_5g_structural_shock(c, 0.0, 0.0, True, "SelfCal (SY=0, CTRL11=1)"),
        "selfcal_split": _run_5g_structural_shock(c, 0.0, 0.5, True, "SelfCal + 0.5 Hz Split"),
        "uncal": _run_5g_structural_shock(c, 0.0015, 0.0, False, "Uncal (SY=0.15%, CTRL11=0)"),
        "uncal_split": _run_5g_structural_shock(c, 0.0015, 2.0, False, "Uncal + 2.0 Hz Split"),
    }

    wall_tot = time.perf_counter() - t_wall_start
    result = {
        "fpga_version": "0x5A550104",
        "g_levels_rms": g_levels,
        "vib_tones_hz": [12.0, 29.0],
        "k_g_hz_per_g": 0.05,
        "k_g2_hz_per_g2": 0.008,
        "wall_s": round(wall_tot, 2),
        "sweeps": sweeps,
        "shocks_5g": shocks,
    }
    out_path = OUT_DIR / "stage1_vre_shock_live.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved Campaign B -> {out_path} ({wall_tot:.1f}s wall)")
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c = connect_triad("192.168.1.10")
    print("Connected to LIVE ZUBoard 1CG 200 MHz 3-Axis Triad (VER=0x5A550104)")
    run_coning_suite(c)
    run_vre_suite(c)


if __name__ == "__main__":
    main()
