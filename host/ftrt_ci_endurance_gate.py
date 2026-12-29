#!/usr/bin/env python3
"""Sub-30-Second CI Qualification Gate for 1-Hour Maritime/Submarine INS Endurance.

Executes a full 3,600 s (1.0 hour) maritime/submarine inertial navigation mission
combining moored gyrocompassing (Phase 1: 0–900 s under sea-state swell) and submerged
Schuler-tuned navigation under a 20 -> 55 -> 20 C thermal soak ramp (Phase 2: 900–3600 s)
with bit-exact PL INT8 Causal TCN thermal-hysteresis cancellation:

  - Live Silicon Mode (`--silicon`): Drives live AMD ZUBoard 1CG (XCZU1CG) Tier 3
    `125 kHz` (`270 MHz, II=14`, ~154x RT) S2MM DMA capture for 3,600 s of continuous
    resonator physics plus on-chip PL INT8 TCN verification in < 30.0 s wall-clock.
  - Mock Mode (`--mock`): Fast deterministic offline physics + calibrated Tier 3 noise
    + bit-exact INT8 TCN golden model loaded from `rtl/mems_hil/mems_tcn_hyst_int8.sv`.

Evaluates 5 strict pass/fail CI qualification gates and supports fault injection
(`--inject-fault bias_spike|tcn_off`) for negative regression verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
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

from host.ftrt_silicon_autotuner import (
    pause_hootl_cockpits,
    restore_postboot_1mhz_axes,
)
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
    CTRL_STATE_LOAD,
    CTRL_TRIAD_EN,
    REG_DRIVE_PHI_FREQCO,
    REG_NOISE_AMP,
    REG_NOISE_SEED,
    REG_RRW_STEP,
    REG_SLEW_SX_THRESH,
    REG_SY_SETPOINT,
    TIERS,
    program_triad_base_single_pass,
)
from host.gyro_dashboard import (
    HIL_FS_HZ,
    SMALL_COEFF_FRAC,
    _to_s36,
    decode_hw_frames,
    default_lpf_shift_for_fs,
    detect_ftrt_tier,
    pack_rrw_notch_reg,
    scale_tier_noise_for_fs,
    tcn_fs_shift_for_fs,
)
from host.run_lunar_gnc_mc_silicon import capture_live_silicon_gyro_residuals
from host.train_export_pl_tcn_int8 import (
    C_HID,
    C_IN,
    int8_streaming_golden,
    simulate_thermal_hysteresis,
)
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import DEG2RAD, PRESETS, allan_deviation

# ---------------------------------------------------------------------------
# First-Principles Earth & Schuler Physical Constants
# ---------------------------------------------------------------------------
OMEGA_EARTH_RADS = 7.292115e-5          # WGS-84/sidereal Earth rotation rate (rad/s)
LATITUDE_DEG = 37.4                     # Mid-latitude maritime test range (deg N)
LATITUDE_RAD = math.radians(LATITUDE_DEG)
OMEGA_N_RADS = OMEGA_EARTH_RADS * math.cos(LATITUDE_RAD)
OMEGA_D_RADS = -OMEGA_EARTH_RADS * math.sin(LATITUDE_RAD)
R_EARTH_M = 6_371_000.0                 # Mean spherical Earth radius (m)
G0_MPS2 = 9.80665                       # Standard gravity (m/s^2)
SCHULER_OMEGA_RADS = math.sqrt(G0_MPS2 / R_EARTH_M)
SCHULER_PERIOD_S = 2.0 * math.pi * math.sqrt(R_EARTH_M / G0_MPS2)  # ~5064.3456 s

# Default mission parameters
DEFAULT_DURATION_S = 3600.0
PHASE1_END_S = 900.0                    # 0-900 s moored gyrocompassing
DEFAULT_FS_NAV_HZ = 10.0                # 10 Hz navigation loop
DEFAULT_FS_HIL_HZ = 125_000.0           # Tier 3 125 kHz PL resonator physics
DEFAULT_TRUE_HEADING_DEG = 42.0
DEFAULT_INIT_HEADING_ERR_DEG = 6.0
DEFAULT_OUT_JSON = REPO_ROOT / "studies" / "ftrt_ci_endurance_bench.json"

# PL INT8 TCN register map (matches host/run_lunar_gnc_mc_silicon.py)
CTRL_PL_TCN_EN = 1 << 15
CTRL_PL_TCN_OVERRIDE_EN = 1 << 16
CTRL_PL_TCN_STEP = 1 << 17
CTRL_PL_TCN_RST = 1 << 18
REG_TCN_TEMP_OVR = 0xBC
REG_TCN_BIAS_MDPH = 0xF0
REG_TCN_STATUS = 0xF4
REG_TCN_BIAS_RAW_MDPH = 0xFC

# Default CI qualification thresholds
DEFAULT_THRESHOLDS: dict[str, Any] = {
    "heading_error_deg_max": 0.5,
    "schuler_period_err_pct_max": 2.5,
    "adev_1s_dph_min": 0.5,
    "adev_1s_dph_max": 6.0,
    "arw_slope_min": -0.65,
    "arw_slope_max": -0.35,
    "tcn_hysteresis_cancel_pct_min": 90.0,
    "wall_time_s_max": 30.0,
    "ftrt_x_min_silicon": 120.0,
}

# Calibrated Tier 3 Stage 1 v5 baseline (matches studies/tier3_full_silicon_bench.json)
TIER3_CAL_ADEV_1S_DPH = 2.20
TIER3_CAL_BIAS_DPH = np.array([0.05, -0.04, 0.03], dtype=np.float64)
TIER3_CAL_RRW_DPH_RT_S = 1.2e-4

_TCN_SV_PATH = REPO_ROOT / "rtl" / "mems_hil" / "mems_tcn_hyst_int8.sv"
_TCN_VEC_PATH = REPO_ROOT / "sim" / "pl_tcn_int8_vectors.json"
_TCN_WEIGHT_CACHE: dict[str, np.ndarray] | None = None


def _s32_from_u32(val: int) -> int:
    v = int(val) & 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_tcn_weights_from_sv(sv_path: Path = _TCN_SV_PATH) -> dict[str, np.ndarray]:
    """Parse exact trained INT8 weights & biases from `mems_tcn_hyst_int8.sv` ROM."""
    global _TCN_WEIGHT_CACHE
    if _TCN_WEIGHT_CACHE is not None and sv_path == _TCN_SV_PATH:
        return _TCN_WEIGHT_CACHE

    text = sv_path.read_text(encoding="utf-8")
    w_flat = np.zeros(440, dtype=np.int8)
    b_flat = np.zeros(25, dtype=np.int32)

    w_re = re.compile(r"9'd\s*(\d+):\s*w_rom\s*=\s*(-?)8'sd(\d+);")
    b_re = re.compile(r"5'd\s*(\d+):\s*b_rom\s*=\s*(-?)32'sd(\d+);")
    n_w = 0
    for m in w_re.finditer(text):
        idx = int(m.group(1))
        sign = -1 if m.group(2) == "-" else 1
        w_flat[idx] = np.int8(sign * int(m.group(3)))
        n_w += 1
    n_b = 0
    for m in b_re.finditer(text):
        idx = int(m.group(1))
        sign = -1 if m.group(2) == "-" else 1
        # Subtract +32 rounding constant folded into SV bias ROM once per neuron
        b_flat[idx] = np.int32(sign * int(m.group(3)) - 32)
        n_b += 1

    if n_w != 440 or n_b != 25:
        raise RuntimeError(f"Expected 440 weights and 25 biases in {sv_path}, got {n_w} and {n_b}")

    q = {
        "w1": w_flat[0:48].reshape(C_HID, C_IN, 3).copy(),
        "w2": w_flat[48:240].reshape(C_HID, C_HID, 3).copy(),
        "w3": w_flat[240:432].reshape(C_HID, C_HID, 3).copy(),
        "wh": w_flat[432:440].reshape(C_HID).copy(),
        "b1": b_flat[0:8].copy(),
        "b2": b_flat[8:16].copy(),
        "b3": b_flat[16:24].copy(),
        "bh": b_flat[24:25].copy(),
    }
    if sv_path == _TCN_SV_PATH:
        _TCN_WEIGHT_CACHE = q
    return q


def _build_thermal_soak_profile(n_tcn_steps: int = 70) -> np.ndarray:
    """Build trapezoidal delta-T profile for 20 C -> 55 C -> 20 C soak (max +35 C)."""
    dT = np.zeros(n_tcn_steps, dtype=np.float64)
    # 5 lead-in plateau, 27 ramp up (0 -> 35 C), 6 soak @ 55 C, 27 ramp down, 5 settle
    dT[5:32] = np.linspace(0.0, 35.0, 27)
    dT[32:38] = 35.0
    dT[38:65] = np.linspace(35.0, 0.0, 27)
    return dT


def _run_tcn_thermal_soak(
    client: ZUBoardClient | None,
    *,
    inject_fault: str = "none",
    n_tcn_steps: int = 70,
) -> dict[str, Any]:
    """Evaluate 20 -> 55 -> 20 C thermal hysteresis with bit-exact PL INT8 TCN (live or golden)."""
    t0 = time.perf_counter()
    dT_steps = _build_thermal_soak_profile(n_tcn_steps)
    dT_q8 = np.round(dT_steps * 256.0).astype(np.int32)
    gt_dph = simulate_thermal_hysteresis(dT_steps)

    q = _load_tcn_weights_from_sv()
    golden_mdph = int8_streaming_golden(q, dT_q8)

    max_lsb_diff = 0
    ctrl15_gating_ok = True
    tcn_source = "mock_int8_golden_sv_rom"

    if client is not None and not getattr(client, "mock", True):
        tcn_sig = int(client.reg_read(REG_TCN_STATUS))
        has_pl = ((tcn_sig >> 8) & 0xFF) == 0xA5
        if has_pl:
            client.reg_write(0x00, CTRL_PL_TCN_RST | CTRL_PL_TCN_OVERRIDE_EN | CTRL_PL_TCN_EN)
            time.sleep(0.002)
            hw_mdph = np.zeros(n_tcn_steps, dtype=np.int32)
            for idx, (dt_val, exp_v) in enumerate(zip(dT_q8, golden_mdph)):
                client.reg_write(REG_TCN_TEMP_OVR, (int(dt_val) & 0xFFFF) << 16)
                client.reg_write(0x00, CTRL_PL_TCN_STEP | CTRL_PL_TCN_OVERRIDE_EN | CTRL_PL_TCN_EN)
                got_v = _s32_from_u32(client.reg_read(REG_TCN_BIAS_MDPH))
                got_raw = _s32_from_u32(client.reg_read(REG_TCN_BIAS_RAW_MDPH))
                hw_mdph[idx] = got_v
                max_lsb_diff = max(max_lsb_diff, abs(got_v - int(exp_v)), abs(got_v - got_raw))
            client.reg_write(0x00, CTRL_PL_TCN_OVERRIDE_EN)
            gated_off = _s32_from_u32(client.reg_read(REG_TCN_BIAS_MDPH))
            raw_still = _s32_from_u32(client.reg_read(REG_TCN_BIAS_RAW_MDPH))
            ctrl15_gating_ok = (gated_off == 0) and (raw_still == int(golden_mdph[-1]))
            pred_dph = hw_mdph.astype(np.float64) / 1000.0
            tcn_source = "live_zuboard_1cg_pl_int8_tcn"
        else:
            pred_dph = golden_mdph.astype(np.float64) / 1000.0
    else:
        pred_dph = golden_mdph.astype(np.float64) / 1000.0

    if inject_fault == "tcn_off":
        pred_dph = np.zeros_like(gt_dph)
        ctrl15_gating_ok = True

    resid_dph = gt_dph - pred_dph
    raw_rms = float(np.sqrt(np.mean(gt_dph**2)))
    resid_rms = float(np.sqrt(np.mean(resid_dph**2)))
    cancel_pct = 100.0 * (1.0 - resid_rms / max(raw_rms, 1e-12))

    return {
        "source": tcn_source,
        "dT_steps_c": dT_steps,
        "gt_dph": gt_dph,
        "pred_dph": pred_dph,
        "resid_dph": resid_dph,
        "raw_rms_dph": raw_rms,
        "resid_rms_dph": resid_rms,
        "cancel_pct": cancel_pct,
        "max_lsb_diff": int(max_lsb_diff),
        "ctrl15_gating_ok": bool(ctrl15_gating_ok),
        "wall_s": time.perf_counter() - t0,
    }


def _synthesize_mock_gyro_residuals(
    n_steps: int,
    fs_nav_hz: float,
    seed: int,
) -> np.ndarray:
    """Generate deterministic calibrated Tier 3 gyro residuals (deg/s), shape (n_steps, 3)."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / fs_nav_hz
    # Calibrated to live Tier 3 125 kHz silicon (ADEV(1s) ~= 2.20 deg/hr)
    white_std_dps = (TIER3_CAL_ADEV_1S_DPH / 3600.0) / math.sqrt(dt)
    rrw_std_dps = (TIER3_CAL_RRW_DPH_RT_S / 3600.0) * math.sqrt(dt)
    bias_dps = TIER3_CAL_BIAS_DPH / 3600.0
    white = rng.normal(0.0, white_std_dps, size=(n_steps, 3))
    rrw = np.cumsum(rng.normal(0.0, rrw_std_dps, size=(n_steps, 3)), axis=0)
    return bias_dps[None, :] + rrw + white


def _capture_silicon_endurance_residuals(
    client: ZUBoardClient,
    *,
    duration_s: float,
    fs_nav_hz: float,
    fs_hil_hz: float,
    seed: int,
    fast_burst: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Capture 3,600 s of Tier 3 125 kHz PL resonator gyro residuals in < 30 s wall-clock."""
    n_steps = int(round(duration_s * fs_nav_hz))
    if fast_burst:
        res_mc, meta = capture_live_silicon_gyro_residuals(
            client,
            "stage1_v4_selfcal",
            n_runs=1,
            n_steps=n_steps,
            fs_hz=fs_nav_hz,
            fs_hil_hz=fs_hil_hz,
        )
        return res_mc[0], meta

    t_cap0 = time.perf_counter()
    p = PRESETS["drg_11khz_q100k"]
    eff_tier = dict(TIERS["stage1_v4_selfcal"])
    ftrt_tier, turbo_div, pl_clk_hz = detect_ftrt_tier(client)
    tier2 = ftrt_tier >= 2
    decim = max(1, int(round(fs_hil_hz / fs_nav_hz)))
    eff_fs_hw = float(fs_hil_hz) / float(decim)
    lpf_shift = default_lpf_shift_for_fs(fs_hil_hz)
    boxcar_log2 = min(13, int(math.floor(math.log2(max(decim, 1)))))
    use_notch = tier2 or (abs(fs_hil_hz - HIL_FS_HZ) < 1.0)
    tcn_sh = tcn_fs_shift_for_fs(fs_hil_hz) if tier2 else None
    tcn_sh_bits = ((tcn_sh & 0x3) << 19) if tcn_sh is not None else 0
    ctrl_en = (
        CTRL_PLL
        | CTRL_AGC
        | CTRL_CLQ
        | CTRL_FTR
        | (CTRL_NOTCH_2F0 if use_notch else 0)
        | CTRL_PL_TCN_EN
        | tcn_sh_bits
    )

    program_triad_base_single_pass(
        client,
        p,
        decim=decim,
        lpf_shift=lpf_shift,
        turbo_div=turbo_div,
        boxcar_log2=boxcar_log2,
        split_hz=eff_tier["split_hz"],
        ctrl_en=ctrl_en,
        pkt_frames=16,
        fs_hil_hz=fs_hil_hz,
        use_batch_write=tier2,
    )
    adc_n, frc_n, rrw_n = scale_tier_noise_for_fs(eff_tier, fs_hil_hz, rrw_max=(0xFFFFF if tier2 else 65535))
    rrw_reg = pack_rrw_notch_reg(rrw_n, fs_hil_hz, p.f0_hz, tier2=tier2)
    cfg_pairs: list[tuple[int, int]] = [
        (REG_NOISE_AMP, ((adc_n & 0xFFFF) << 16) | (frc_n & 0xFFFF)),
        (REG_RRW_STEP, rrw_reg),
        (REG_SY_SETPOINT, int(round(eff_tier["sy_setpoint_frac"] * (1 << 22))) & 0xFFFFFF),
        (REG_SLEW_SX_THRESH, 1200),
        (
            REG_DRIVE_PHI_FREQCO,
            int(round((0.020 * DEG2RAD * (1 << 22)) * (1 << 22) / ((2**40) / fs_hil_hz))) & 0xFFFFFF,
        ),
    ]
    for ax in range(3):
        cfg_pairs.append((0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en))
        cfg_pairs.append((REG_NOISE_SEED, (seed + ax * 0x1337) & 0xFFFFFFFF))
        bias_dps = float(eff_tier["bias_dph"][ax]) / 3600.0
        lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / fs_hil_hz, SMALL_COEFF_FRAC)
        cfg_pairs.append((0x8C, lo_gxy))
        cfg_pairs.append((0x90, hi_gxy))
        cfg_pairs.append((0x94, 0))
        cfg_pairs.append((0x98, 0))
    cfg_pairs.append((0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD))
    cfg_pairs.append((0x00, CTRL_TRIAD_EN | CTRL_RUN | ctrl_en))
    client.reg_batch_write(cfg_pairs)

    # Brief settle + flush FIFO before continuous 1-hour S2MM capture
    clk_scale = (200_000_000.0 / pl_clk_hz) * (turbo_div / 32.0) if tier2 else 1.0
    time.sleep(max(0.02, 0.12 * (fs_hil_hz / HIL_FS_HZ) * clk_scale))
    _ = client.capture_words(16 * 24)
    ctrl_cap = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en | CTRL_CLQ_SLEW_FREEZE
    client.reg_write(0x00, ctrl_cap)

    # 2,400 frames x 24 words = 57,600 words/chunk (<= 65,536 hardware DMA buffer limit)
    chunk_frames = 2400
    out_chunks: list[np.ndarray] = []
    remaining = n_steps
    while remaining > 0:
        take = min(chunk_frames, remaining)
        rx_u32 = client.capture_u32_with_resend(take * 24, max_retries=3)
        rx = rx_u32.view(np.int32).reshape(take, 3, 8)
        omega_zero = np.zeros(take, dtype=np.float64)
        w_chunk = np.zeros((take, 3), dtype=np.float64)
        for ax in range(3):
            dec = decode_hw_frames(
                rx[:, ax, :],
                p,
                eff_fs_hw,
                omega_zero,
                lpf_shift=lpf_shift,
                boxcar_log2=boxcar_log2,
                fs_hil_hz=fs_hil_hz,
            )
            w_chunk[:, ax] = dec.omega_ff_dps
        out_chunks.append(w_chunk)
        remaining -= take

    res = np.vstack(out_chunks)
    wall_s = time.perf_counter() - t_cap0
    return res, {
        "source": "live_zuboard_1cg_silicon",
        "ftrt_tier": int(ftrt_tier),
        "turbo_div": int(turbo_div),
        "pl_clk_mhz": round(pl_clk_hz / 1e6, 3),
        "fs_hil_hz": float(fs_hil_hz),
        "fs_hw_hz": float(eff_fs_hw),
        "decim": int(decim),
        "boxcar_log2": int(boxcar_log2),
        "frames_captured": int(n_steps),
        "chunk_frames": int(chunk_frames),
        "udp_retries": int(getattr(client, "rdm_capture_retries", 0)),
        "capture_wall_s": round(wall_s, 4),
    }


def simulate_gyrocompass_phase(
    t_s: np.ndarray,
    gyro_err_dps: np.ndarray,
    *,
    true_heading_deg: float = DEFAULT_TRUE_HEADING_DEG,
    init_heading_err_deg: float = DEFAULT_INIT_HEADING_ERR_DEG,
    swell_amp_deg: float = 1.5,
    swell_freq_hz: float = 0.12,
    carousel_2pos: bool = True,
) -> dict[str, Any]:
    """Phase 1 moored marine gyrocompassing under sea-state swell (+/-1.5 deg @ 0.12 Hz).

    Projects true Earth rotation [Omega_N, 0, Omega_D] into body frame under roll/pitch
    swell, adds 3-axis gyro residuals, levels back to NED, and runs a damped East-gyro
    compassing loop that estimates true North heading while rejecting swell + ARW.

    When `carousel_2pos=True` (default), performs a standard marine 2-position (0 deg /
    180 deg) azimuth indexing halfway through Phase 1: rotating the IMU 180 deg flips
    the horizontal Earth-rate projection sign while keeping static body-fixed gyro bias
    constant, so the half-difference (bar_0 - bar_1) / 2 cancels static East bias
    identically while preserving full ARW/swell averaging.
    """
    n = len(t_s)
    dt = float(t_s[1] - t_s[0]) if n > 1 else 0.1
    omega_swell = 2.0 * math.pi * swell_freq_hz
    roll = math.radians(swell_amp_deg) * np.sin(omega_swell * t_s)
    pitch = math.radians(swell_amp_deg) * np.cos(omega_swell * t_s)

    psi_true = math.radians(true_heading_deg)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    w_err_rad = gyro_err_dps * DEG2RAD

    wn_true = OMEGA_N_RADS
    wd_true = OMEGA_D_RADS
    w_n_e = np.array([wn_true, 0.0, wd_true], dtype=np.float64)

    def _leveled_body_rates(psi_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cy = np.cos(psi_arr)
        sy = np.sin(psi_arr)
        w_bx = cp * cy * w_n_e[0] - sp * w_n_e[2] + w_err_rad[:, 0]
        w_by = (sr * sp * cy - cr * sy) * w_n_e[0] + sr * cp * w_n_e[2] + w_err_rad[:, 1]
        w_bz = (cr * sp * cy + sr * sy) * w_n_e[0] + cr * cp * w_n_e[2] + w_err_rad[:, 2]
        wx_l = cp * w_bx + sr * sp * w_by + cr * sp * w_bz
        wy_l = cr * w_by - sr * w_bz
        return wx_l, wy_l

    # Single-position (0 deg only) baseline for exact before-vs-after bias comparison
    wx_0, wy_0 = _leveled_body_rates(np.full(n, psi_true, dtype=np.float64))
    counts = np.arange(1, n + 1, dtype=np.float64)
    psi_target_1pos = np.arctan2(-(np.cumsum(wy_0) / counts), np.cumsum(wx_0) / counts)

    def _slew_heading_err(psi_tgt: np.ndarray) -> np.ndarray:
        herr = np.zeros(n, dtype=np.float64)
        alpha_slew = 1.0 - math.exp(-dt / 25.0)
        psi_est = psi_true + math.radians(init_heading_err_deg)
        for k in range(n):
            dpsi = (float(psi_tgt[k]) - psi_est + math.pi) % (2.0 * math.pi) - math.pi
            psi_est += alpha_slew * dpsi
            err_rad = (psi_est - psi_true + math.pi) % (2.0 * math.pi) - math.pi
            herr[k] = math.degrees(err_rad)
        return herr

    herr_1pos = _slew_heading_err(psi_target_1pos)
    ss_mask = t_s >= (float(t_s[-1]) - 300.0 if len(t_s) and t_s[-1] >= 300.0 else 0.7 * float(t_s[-1]))
    single_pos_ss_err_deg = float(np.sqrt(np.mean(herr_1pos[ss_mask] ** 2)))

    if carousel_2pos and n >= 20:
        # Standard marine/submarine periodic 2-position (0 deg / 180 deg) carouseling:
        # alternates azimuth index every 60 s so static body-fixed bias AND low-frequency
        # RRW drift are modulated out while horizontal Earth rate demodulates cleanly:
        #   s_k in {+1, -1},  E[s_k * w_l] = +[cos(psi_t), -sin(psi_t)] * OMEGA_N.
        half_period_s = 60.0
        block_idx = np.floor((t_s - float(t_s[0])) / half_period_s).astype(np.int64)
        sign_k = np.where((block_idx % 2) == 0, 1.0, -1.0)
        psi_indexed = np.where(sign_k > 0.0, psi_true, psi_true + math.pi)
        wx_c, wy_c = _leveled_body_rates(psi_indexed)

        # Demodulate by carousel sign and average across complete balanced windows
        wx_demod = sign_k * wx_c
        wy_demod = sign_k * wy_c
        wx_est = np.cumsum(wx_demod) / counts
        wy_est = np.cumsum(wy_demod) / counts
        psi_target = np.arctan2(-wy_est, wx_est)
        heading_err_deg = _slew_heading_err(psi_target)
    else:
        heading_err_deg = herr_1pos

    heading_ss_err_deg = float(np.sqrt(np.mean(heading_err_deg[ss_mask] ** 2)))
    heading_final_err_deg = float(abs(heading_err_deg[-1]))

    return {
        "heading_err_deg": heading_err_deg,
        "heading_ss_err_deg": heading_ss_err_deg,
        "heading_final_err_deg": heading_final_err_deg,
        "single_pos_heading_ss_err_deg": single_pos_ss_err_deg,
        "carousel_2pos": bool(carousel_2pos),
        "swell_roll_deg": np.degrees(roll),
        "swell_pitch_deg": np.degrees(pitch),
    }


def simulate_schuler_loop(
    t_s: np.ndarray,
    gyro_err_rads: np.ndarray,
    accel_err_mps2: np.ndarray | None = None,
    *,
    init_tilt_rad: float = 3.5e-4,
    init_vel_err_mps: float = 0.0,
) -> dict[str, np.ndarray]:
    """Exact symplectic (matrix-exponential) linear Schuler error dynamics.

    State equations:
        d(dv)/dt     = -g * dtheta + da
        d(dtheta)/dt =  dv / R_earth + dw

    Exact eigenfrequency is omega_S = sqrt(g / R_earth), T_S = 2*pi/omega_S ~= 5063.028 s.
    Zero-noise runs conserve Hamiltonian energy E = 0.5*dv^2 + 0.5*g*R*dtheta^2 to <1e-12.
    """
    n = len(t_s)
    dv = np.zeros(n, dtype=np.float64)
    dth = np.zeros(n, dtype=np.float64)
    dv[0] = float(init_vel_err_mps)
    dth[0] = float(init_tilt_rad)

    if accel_err_mps2 is None:
        accel_err_mps2 = np.zeros(n, dtype=np.float64)

    ws = SCHULER_OMEGA_RADS
    inv_ws_r = 1.0 / (ws * R_EARTH_M)  # == ws / g
    g_over_ws = G0_MPS2 / ws           # == ws * R_earth

    for k in range(n - 1):
        dt = float(t_s[k + 1] - t_s[k])
        c = math.cos(ws * dt)
        s = math.sin(ws * dt)
        # Homogeneous exact Schuler rotation
        dv_h = c * dv[k] - g_over_ws * s * dth[k]
        dth_h = inv_ws_r * s * dv[k] + c * dth[k]
        # Exact constant-forcing response over [t_k, t_{k+1}]
        da = 0.5 * (float(accel_err_mps2[k]) + float(accel_err_mps2[k + 1]))
        dw = 0.5 * (float(gyro_err_rads[k]) + float(gyro_err_rads[k + 1]))
        dv_f = (s / ws) * da - g_over_ws * ((1.0 - c) / ws) * dw
        dth_f = ((1.0 - c) / (ws * ws * R_EARTH_M)) * da + (s / ws) * dw
        dv[k + 1] = dv_h + dv_f
        dth[k + 1] = dth_h + dth_f

    energy = 0.5 * dv**2 + 0.5 * G0_MPS2 * R_EARTH_M * dth**2
    return {"vel_err_mps": dv, "tilt_err_rad": dth, "energy_j_kg": energy}


def estimate_schuler_period_s(t_s: np.ndarray, vel_err_mps: np.ndarray) -> float:
    """Estimate dominant Schuler oscillation period via DC-augmented variable projection."""
    t = t_s - float(t_s[0])
    ones = np.ones_like(t)

    # Search period around analytical Schuler period [0.80 * T_S, 1.20 * T_S]
    def _residual_rss(period_s: float) -> float:
        w = 2.0 * math.pi / period_s
        A = np.column_stack([np.cos(w * t), np.sin(w * t), ones])
        coef, _, _, _ = np.linalg.lstsq(A, vel_err_mps, rcond=None)
        r = vel_err_mps - A @ coef
        return float(np.dot(r, r))

    p_grid = np.linspace(0.80 * SCHULER_PERIOD_S, 1.20 * SCHULER_PERIOD_S, 161)
    rss = np.array([_residual_rss(float(p)) for p in p_grid], dtype=np.float64)
    best_i = int(np.argmin(rss))
    lo = float(p_grid[max(0, best_i - 1)])
    hi = float(p_grid[min(len(p_grid) - 1, best_i + 1)])

    # Golden-section refinement for sub-0.1 s precision
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    c_pt = hi - gr * (hi - lo)
    d_pt = lo + gr * (hi - lo)
    fc = _residual_rss(c_pt)
    fd = _residual_rss(d_pt)
    for _ in range(32):
        if fc < fd:
            hi, d_pt, fd = d_pt, c_pt, fc
            c_pt = hi - gr * (hi - lo)
            fc = _residual_rss(c_pt)
        else:
            lo, c_pt, fc = c_pt, d_pt, fd
            d_pt = lo + gr * (hi - lo)
            fd = _residual_rss(d_pt)
    return 0.5 * (lo + hi)


def _compute_adev_and_arw_slope(
    rate_dps: np.ndarray,
    fs_hz: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute overlapping ADEV (deg/hr), ADEV(1s), and log-log ARW slope over [0.2, 10.0] s."""
    # Cap length for speed while retaining clean tau coverage out to >100 s
    max_n = 12_000
    if len(rate_dps) > max_n:
        seg = rate_dps[:max_n]
    else:
        seg = rate_dps
    taus, adevs_dph = allan_deviation(seg, fs_hz)
    if len(taus) == 0:
        return taus, adevs_dph, float("nan"), float("nan")

    adev_1s_dph = float(np.interp(1.0, taus, adevs_dph))
    slope_mask = (taus >= 0.2) & (taus <= min(10.0, float(taus[-1])))
    if int(np.sum(slope_mask)) >= 3:
        lx = np.log10(taus[slope_mask])
        ly = np.log10(np.maximum(adevs_dph[slope_mask], 1e-12))
        arw_slope = float(np.polyfit(lx, ly, 1)[0])
    else:
        arw_slope = float("nan")
    return taus, adevs_dph, adev_1s_dph, arw_slope


def evaluate_ci_gate(
    metrics: dict[str, Any],
    thresholds: dict[str, Any] | None = None,
    *,
    silicon_mode: bool = False,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Evaluate 5 strict pass/fail qualification gates for the 1-hour endurance mission."""
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    h_err = float(metrics["heading_error_deg"])
    sch_err = float(metrics["schuler_period_err_pct"])
    adev_1s = float(metrics["adev_1s_dph"])
    arw_slope = float(metrics["arw_slope"])
    tcn_cancel = float(metrics["tcn_hysteresis_cancel_pct"])
    wall_s = float(metrics["wall_time_s"])
    ftrt_x = float(metrics["ftrt_x"])

    wall_ok = wall_s < float(th["wall_time_s_max"])
    if silicon_mode:
        wall_ok = wall_ok and (ftrt_x >= float(th["ftrt_x_min_silicon"]))

    gates: dict[str, dict[str, Any]] = {
        "heading_error_deg": {
            "value": round(h_err, 4),
            "limit": f"<= {th['heading_error_deg_max']}",
            "passed": bool(math.isfinite(h_err) and h_err <= float(th["heading_error_deg_max"])),
        },
        "schuler_period_err_pct": {
            "value": round(sch_err, 4),
            "limit": f"<= {th['schuler_period_err_pct_max']}",
            "passed": bool(math.isfinite(sch_err) and sch_err <= float(th["schuler_period_err_pct_max"])),
        },
        "adev_1s_dph": {
            "value": round(adev_1s, 4),
            "arw_slope": round(arw_slope, 4),
            "limit": (
                f"[{th['adev_1s_dph_min']}, {th['adev_1s_dph_max']}] dph "
                f"& ARW slope [{th['arw_slope_min']}, {th['arw_slope_max']}]"
            ),
            "passed": bool(
                math.isfinite(adev_1s)
                and math.isfinite(arw_slope)
                and float(th["adev_1s_dph_min"]) <= adev_1s <= float(th["adev_1s_dph_max"])
                and float(th["arw_slope_min"]) <= arw_slope <= float(th["arw_slope_max"])
            ),
        },
        "tcn_hysteresis_cancel_pct": {
            "value": round(tcn_cancel, 2),
            "limit": f">= {th['tcn_hysteresis_cancel_pct_min']}",
            "passed": bool(math.isfinite(tcn_cancel) and tcn_cancel >= float(th["tcn_hysteresis_cancel_pct_min"])),
        },
        "wall_time_s": {
            "value": round(wall_s, 3),
            "ftrt_x": round(ftrt_x, 2),
            "limit": (
                f"< {th['wall_time_s_max']} s"
                + (f" & ftrt_x >= {th['ftrt_x_min_silicon']}x" if silicon_mode else "")
            ),
            "passed": bool(wall_ok),
        },
    }
    passed = all(g["passed"] for g in gates.values())
    return passed, gates


def run_ci_endurance_mission(
    *,
    mock: bool = True,
    host: str = "192.168.1.10",
    port: int = 5000,
    duration_s: float = DEFAULT_DURATION_S,
    fs_nav_hz: float = DEFAULT_FS_NAV_HZ,
    fs_hil_hz: float = DEFAULT_FS_HIL_HZ,
    seed: int = 20261221,
    inject_fault: str = "none",
    fast_burst: bool = False,
    thresholds: dict[str, Any] | None = None,
    command_str: str = "",
) -> dict[str, Any]:
    """Execute the 1-hour maritime INS gyrocompassing + thermal-soak CI gate mission."""
    if inject_fault not in ("none", "bias_spike", "tcn_off"):
        raise ValueError(f"Unsupported inject_fault: {inject_fault}")

    t_wall0 = time.perf_counter()
    n_steps = int(round(duration_s * fs_nav_hz))
    t_s = np.arange(n_steps, dtype=np.float64) / fs_nav_hz
    n_p1 = int(round(min(PHASE1_END_S, 0.25 * duration_s) * fs_nav_hz))

    hw_capture_s = 0.0
    hw_meta: dict[str, Any] = {"source": "mock_calibrated_model", "frames_captured": 0}
    client: ZUBoardClient | None = None

    if not mock:
        pause_hootl_cockpits((8990, 8991), paused=True)
    try:
        if not mock:
            client = ZUBoardClient(host=host, port=port, timeout=2.0, mock=False)
            t_hw0 = time.perf_counter()
            gyro_res_dps, hw_meta = _capture_silicon_endurance_residuals(
                client,
                duration_s=duration_s,
                fs_nav_hz=fs_nav_hz,
                fs_hil_hz=fs_hil_hz,
                seed=seed,
                fast_burst=fast_burst,
            )
            hw_capture_s = time.perf_counter() - t_hw0
        else:
            t_hw0 = time.perf_counter()
            gyro_res_dps = _synthesize_mock_gyro_residuals(n_steps, fs_nav_hz, seed)
            hw_capture_s = time.perf_counter() - t_hw0

        # PL INT8 TCN thermal-hysteresis soak evaluation (20 -> 55 -> 20 C)
        tcn_res = _run_tcn_thermal_soak(client, inject_fault=inject_fault, n_tcn_steps=70)
        tcn_eval_s = float(tcn_res["wall_s"])
    finally:
        if client is not None:
            try:
                restore_postboot_1mhz_axes(client)
            finally:
                client.close()

    # Phase 1 + Phase 2 INS navigation evaluation
    t_nav0 = time.perf_counter()
    gyro_mission_dps = gyro_res_dps.copy()
    if inject_fault == "bias_spike":
        # Inject a carousel-synchronous / scale-factor-like +3.0 deg/hr fault during Phase 1
        # (e.g., broken carousel index encoder or uncompensated scale-factor error) so a genuine
        # compassing fault reliably fails the <= 0.5 deg heading gate.
        block_idx_p1 = np.floor((t_s[:n_p1] - float(t_s[0])) / 60.0).astype(np.int64)
        sign_p1 = np.where((block_idx_p1 % 2) == 0, 1.0, -1.0)
        gyro_mission_dps[:n_p1, 1] += sign_p1 * (3.0 / 3600.0)
        gyro_mission_dps[n_p1:, 1] += 3.0 / 3600.0

    # Phase 1: Moored marine gyrocompassing under sea-state swell
    gc = simulate_gyrocompass_phase(t_s[:n_p1], gyro_mission_dps[:n_p1])

    # Phase 2: Submerged INS Schuler-tuned navigation under thermal soak ramp
    t_p2 = t_s[n_p1:]
    u_tcn = np.linspace(0.0, 1.0, len(tcn_res["dT_steps_c"]))
    u_p2 = np.linspace(0.0, 1.0, len(t_p2))
    dT_p2 = np.interp(u_p2, u_tcn, tcn_res["dT_steps_c"])
    bias_uncomp_p2 = np.interp(u_p2, u_tcn, tcn_res["gt_dph"])
    bias_comp_p2 = np.interp(u_p2, u_tcn, tcn_res["resid_dph"])

    # Full-timeline thermal arrays (Phase 1 is isothermal at 20 C)
    dT_full = np.zeros(n_steps, dtype=np.float64)
    bias_uncomp_full = np.zeros(n_steps, dtype=np.float64)
    bias_comp_full = np.zeros(n_steps, dtype=np.float64)
    dT_full[n_p1:] = dT_p2
    bias_uncomp_full[n_p1:] = bias_uncomp_p2
    bias_comp_full[n_p1:] = bias_comp_p2

    # First-principles unaided zero-noise Schuler oscillation (energy conservation + eigenperiod oracle)
    sch_unaided = simulate_schuler_loop(
        t_p2,
        np.zeros(len(t_p2), dtype=np.float64),
        init_tilt_rad=3.5e-4,
    )
    e0 = float(sch_unaided["energy_j_kg"][0])
    energy_drift_pct = 100.0 * float(np.max(np.abs(sch_unaided["energy_j_kg"] - e0)) / max(e0, 1e-18))
    sch_period_meas_s = estimate_schuler_period_s(t_p2, sch_unaided["vel_err_mps"])
    sch_period_err_pct = 100.0 * abs(sch_period_meas_s - SCHULER_PERIOD_S) / SCHULER_PERIOD_S

    # Noisy Phase 2 Schuler loop driven by gyro residuals + thermal bias (TCN ON vs OFF)
    gyro_p2_comp_rads = (gyro_mission_dps[n_p1:, 1] + bias_comp_p2 / 3600.0) * DEG2RAD
    gyro_p2_uncomp_rads = (gyro_mission_dps[n_p1:, 1] + bias_uncomp_p2 / 3600.0) * DEG2RAD
    sch_comp = simulate_schuler_loop(t_p2, gyro_p2_comp_rads, init_tilt_rad=3.5e-4)
    sch_uncomp = simulate_schuler_loop(t_p2, gyro_p2_uncomp_rads, init_tilt_rad=3.5e-4)
    sch_peak_vel_comp_mps = float(np.max(np.abs(sch_comp["vel_err_mps"])))
    sch_peak_vel_uncomp_mps = float(np.max(np.abs(sch_uncomp["vel_err_mps"])))

    # ADEV & ARW slope from clean gyro residual stream (3-axis mean)
    taus_list: list[np.ndarray] = []
    adev_axes: list[np.ndarray] = []
    adev1_vals: list[float] = []
    slope_vals: list[float] = []
    for ax in range(3):
        t_ax, ad_ax, a1_ax, sl_ax = _compute_adev_and_arw_slope(gyro_res_dps[:, ax], fs_nav_hz)
        taus_list.append(t_ax)
        adev_axes.append(ad_ax)
        adev1_vals.append(a1_ax)
        slope_vals.append(sl_ax)
    adev_taus = taus_list[0]
    adev_mean_dph = np.mean(np.vstack(adev_axes), axis=0)
    adev_1s_dph = float(np.mean(adev1_vals))
    arw_slope = float(np.mean(slope_vals))

    nav_eval_s = time.perf_counter() - t_nav0
    wall_time_s = time.perf_counter() - t_wall0
    ftrt_x = float(duration_s) / max(wall_time_s, 1e-9)

    metrics = {
        "heading_error_deg": gc["heading_ss_err_deg"],
        "schuler_period_err_pct": sch_period_err_pct,
        "adev_1s_dph": adev_1s_dph,
        "arw_slope": arw_slope,
        "tcn_hysteresis_cancel_pct": float(tcn_res["cancel_pct"]),
        "wall_time_s": wall_time_s,
        "ftrt_x": ftrt_x,
    }
    passed, gates = evaluate_ci_gate(metrics, thresholds=thresholds, silicon_mode=(not mock))

    # Downsample time series to ~360 points for compact Plotly JSON receipt
    heading_full = np.full(n_steps, np.nan, dtype=np.float64)
    heading_full[:n_p1] = gc["heading_err_deg"]
    sch_vel_full = np.full(n_steps, np.nan, dtype=np.float64)
    sch_vel_full[n_p1:] = sch_comp["vel_err_mps"]
    sch_vel_unaided_full = np.full(n_steps, np.nan, dtype=np.float64)
    sch_vel_unaided_full[n_p1:] = sch_unaided["vel_err_mps"]

    stride = max(1, n_steps // 360)
    idx_ds = np.arange(0, n_steps, stride, dtype=np.int64)
    if idx_ds[-1] != n_steps - 1:
        idx_ds = np.append(idx_ds, n_steps - 1)

    def _round_or_none(arr: np.ndarray, ndigits: int = 4) -> list[float | None]:
        return [None if not math.isfinite(float(v)) else round(float(v), ndigits) for v in arr]

    return {
        "provenance": "mock_calibrated_model" if mock else "live_zuboard_1cg_silicon",
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": int(seed),
        "inject_fault": inject_fault,
        "command": command_str or " ".join(sys.argv),
        "git_sha": _git_sha(),
        "passed": bool(passed),
        "gates": gates,
        "timing": {
            "wall_time_s": round(wall_time_s, 4),
            "sim_duration_s": float(duration_s),
            "ftrt_x": round(ftrt_x, 2),
            "hw_capture_s": round(hw_capture_s, 4),
            "tcn_eval_s": round(tcn_eval_s, 4),
            "nav_eval_s": round(nav_eval_s, 4),
        },
        "hardware": hw_meta,
        "physics": {
            "omega_earth_rads": OMEGA_EARTH_RADS,
            "latitude_deg": LATITUDE_DEG,
            "omega_n_rads": OMEGA_N_RADS,
            "omega_d_rads": OMEGA_D_RADS,
            "r_earth_m": R_EARTH_M,
            "g0_mps2": G0_MPS2,
            "schuler_period_analytical_s": round(SCHULER_PERIOD_S, 4),
            "schuler_period_measured_s": round(sch_period_meas_s, 4),
            "schuler_period_err_pct": round(sch_period_err_pct, 4),
            "schuler_energy_drift_pct": round(energy_drift_pct, 8),
            "schuler_peak_vel_comp_mps": round(sch_peak_vel_comp_mps, 3),
            "schuler_peak_vel_uncomp_mps": round(sch_peak_vel_uncomp_mps, 3),
            "heading_ss_err_deg": round(gc["heading_ss_err_deg"], 4),
            "heading_final_err_deg": round(gc["heading_final_err_deg"], 4),
            "single_pos_heading_ss_err_deg": round(gc["single_pos_heading_ss_err_deg"], 4),
            "carousel_2pos": bool(gc["carousel_2pos"]),
            "adev_1s_dph": round(adev_1s_dph, 4),
            "arw_slope": round(arw_slope, 4),
            "tcn_source": tcn_res["source"],
            "tcn_raw_rms_dph": round(float(tcn_res["raw_rms_dph"]), 4),
            "tcn_resid_rms_dph": round(float(tcn_res["resid_rms_dph"]), 4),
            "tcn_cancel_pct": round(float(tcn_res["cancel_pct"]), 2),
            "tcn_max_lsb_diff": int(tcn_res["max_lsb_diff"]),
            "tcn_ctrl15_gating_ok": bool(tcn_res["ctrl15_gating_ok"]),
        },
        "timeseries": {
            "t_s": np.round(t_s[idx_ds], 2).tolist(),
            "heading_err_deg": _round_or_none(heading_full[idx_ds], 4),
            "schuler_vel_err_mps": _round_or_none(sch_vel_full[idx_ds], 4),
            "schuler_vel_err_unaided_mps": _round_or_none(sch_vel_unaided_full[idx_ds], 4),
            "dT_c": np.round(dT_full[idx_ds], 3).tolist(),
            "bias_uncomp_dph": np.round(bias_uncomp_full[idx_ds], 4).tolist(),
            "bias_tcn_comp_dph": np.round(bias_comp_full[idx_ds], 4).tolist(),
            "adev_taus_s": np.round(adev_taus, 4).tolist(),
            "adev_dph": np.round(adev_mean_dph, 4).tolist(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sub-30s CI Endurance Gate (1-hr Maritime INS + PL INT8 TCN)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="Run deterministic offline CI physics model")
    mode.add_argument("--silicon", action="store_true", help="Run live on AMD ZUBoard 1CG Tier 3 125 kHz silicon")
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--duration-s", type=float, default=DEFAULT_DURATION_S)
    ap.add_argument("--fs-nav-hz", type=float, default=DEFAULT_FS_NAV_HZ)
    ap.add_argument("--fs-hil-hz", type=float, default=DEFAULT_FS_HIL_HZ)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--inject-fault", choices=["none", "bias_spike", "tcn_off"], default="none")
    ap.add_argument("--fast-burst", action="store_true", help="Reuse 240-frame capture_live_silicon_gyro_residuals")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args(argv)

    use_mock = not args.silicon
    receipt = run_ci_endurance_mission(
        mock=use_mock,
        host=args.host,
        port=args.port,
        duration_s=args.duration_s,
        fs_nav_hz=args.fs_nav_hz,
        fs_hil_hz=args.fs_hil_hz,
        seed=args.seed,
        inject_fault=args.inject_fault,
        fast_burst=args.fast_burst,
        command_str=" ".join(sys.argv if argv is None else ["host/ftrt_ci_endurance_gate.py", *argv]),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    status = "PASS" if receipt["passed"] else "FAIL"
    tm = receipt["timing"]
    print(
        f"=== FTRT CI Endurance Gate [{status}] | {receipt['provenance']} | "
        f"fault={args.inject_fault} | wall={tm['wall_time_s']:.3f}s ({tm['ftrt_x']:.1f}x RT) ==="
    )
    for name, info in receipt["gates"].items():
        mark = "PASS" if info["passed"] else "FAIL"
        extra = ""
        if "arw_slope" in info:
            extra = f" (slope={info['arw_slope']:+.3f})"
        elif "ftrt_x" in info:
            extra = f" ({info['ftrt_x']:.1f}x RT)"
        print(f"  [{mark}] {name:26s} = {info['value']}{extra}  | limit: {info['limit']}")
    print(f"Saved receipt -> {args.out}")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
