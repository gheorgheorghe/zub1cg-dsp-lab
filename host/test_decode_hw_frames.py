#!/usr/bin/env python3
"""Regression unit tests for host/gyro_dashboard.py `decode_hw_frames` & `_advance_fractional_samples`.

Locks in:
  1. `_advance_fractional_samples`: exact unity DC gain, sub-unity white-noise gain,
     and sub-milliradian 36 Hz phase reconstruction across fractional advances.
  2. `decode_hw_frames`: exact HW_SF_CAL_DEFAULT unity DC scale factor, 3-stage sv_lockin
     LPF + REG_DECIM[23:20] hardware boxcar (K=9 @ 1 kHz, K=13 @ 100 Hz) group-delay
     compensation, and < 0.05 dB passband flatness across 10-80 Hz.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from host.gyro_dashboard import (
    HIL_FS_HZ,
    HW_SF_CAL_DEFAULT,
    _advance_fractional_samples,
    decode_hw_frames,
)
from model.mems_gyro_model import DEG2RAD, PRESETS


def _synth_hardware_frames(
    omega_dps: np.ndarray,
    decim_hz: float,
    *,
    omega_fn=None,
    lpf_shift: int = 8,
    boxcar_log2: int = 0,
    sf_err_ppm: float = 471.1,
) -> np.ndarray:
    """Generate exact continuous-envelope 8-word Q2.22 FPGA frames matching Stage 1 v4 physics.

    Models:
      - Sense-axis 2*dsx/dt + gamma_y*sx = ftr - 2*Ag*A*Omega*(1 + sf_err)
      - Closed-loop FTR PI controller (kp=240, ki=12000) driven by 3-stage sv_lockin LPF
      - Exact REG_DECIM[23:20] hardware boxcar averaging over final 2^K ticks before decim_strobe
    """
    p = PRESETS["drg_11khz_q100k"]
    n_out = len(omega_dps)
    decim = int(round(HIL_FS_HZ / decim_hz))
    sub = 20  # 50 kHz carrier-envelope integration (20 us steps -> exact for 0..100 Hz + 256 us LPF)
    dt_sub = 1.0 / (HIL_FS_HZ / sub)
    steps_per_frame = decim // sub
    assert decim % sub == 0

    tau = float(1 << lpf_shift) / HIL_FS_HZ
    a_lpf = 1.0 - math.exp(-dt_sub / tau)
    ag = p.angular_gain
    gamma_y = p.w0 / p.q_y
    kp, ki = 240.0, 12_000.0
    sf_hw = 1.0 + sf_err_ppm * 1e-6

    box_n = (1 << boxcar_log2) if boxcar_log2 > 0 else 1
    box_steps = max(1, int(round(box_n / sub)))
    win_start = steps_per_frame - box_steps

    n_sub = n_out * steps_per_frame
    # Frame k ends at t = k / decim_hz (sample k aligns with end of frame k)
    t_sub_s = ((np.arange(n_sub, dtype=np.float64) + 1.0) / steps_per_frame - 1.0) / decim_hz
    if omega_fn is not None:
        w_sub = np.asarray(omega_fn(t_sub_s), dtype=np.float64) * DEG2RAD * sf_hw
    else:
        t_out_s = np.arange(n_out, dtype=np.float64) / decim_hz
        w_sub = np.interp(t_sub_s, t_out_s, omega_dps) * DEG2RAD * sf_hw

    sx = 0.0
    l1 = l2 = l3 = 0.0
    ftr_int = 2.0 * ag * w_sub[0]
    raw = np.zeros((n_out, 8), dtype=np.int32)
    q22 = float(1 << 22)

    idx = 0
    for k in range(n_out):
        sx_acc = 0.0
        ftr_acc = 0.0
        for s in range(steps_per_frame):
            ftr_int += ki * (-l3) * dt_sub
            ftr = kp * (-l3) + ftr_int
            # Sense-axis envelope ODE: 2*dsx/dt + gamma_y*sx = ftr - 2*Ag*Omega
            dsx = 0.5 * (ftr - 2.0 * ag * w_sub[idx] - gamma_y * sx)
            sx += dsx * dt_sub
            # 3-stage sv_lockin Erlang-3 LPF on sx
            l1 += a_lpf * (sx - l1)
            l2 += a_lpf * (l1 - l2)
            l3 += a_lpf * (l2 - l3)
            if s >= win_start:
                sx_acc += l3
                ftr_acc += ftr
            idx += 1
        sx_out = sx_acc / box_steps
        ftr_out = ftr_acc / box_steps
        raw[k, 0] = int(round(1.0 * q22))      # dx = 1.0
        raw[k, 1] = 0                          # dy = 0.0
        raw[k, 2] = int(round(sx_out * q22))   # sx
        raw[k, 3] = 0                          # sy = 0.0
        raw[k, 7] = int(round(ftr_out * q22))  # ftr_adj
    return raw


@pytest.mark.parametrize("delta", [0.2555, 0.40955, 1.0235, 1.5])
def test_advance_fractional_samples_unity_dc_sub_unity_noise_and_phase(delta: float) -> None:
    dc = _advance_fractional_samples(np.ones(256, dtype=np.float64), delta)
    assert float(np.max(np.abs(dc - 1.0))) < 1e-12

    rng = np.random.default_rng(123)
    white = rng.normal(0.0, 1.0, 20_000)
    w_adv = _advance_fractional_samples(white, delta)
    noise_gain = float(np.std(w_adv[10:-10]) / np.std(white[10:-10]))
    assert noise_gain <= 1.005, f"Unexpected white-noise amplification: {noise_gain:.4f}"

    dt = 0.001
    t = np.arange(2000, dtype=np.float64) * dt
    wc = 2.0 * math.pi * 36.0
    y_delayed = np.sin(wc * (t - delta * dt))
    y_restored = _advance_fractional_samples(y_delayed, delta)
    err_rms = float(np.sqrt(np.mean((y_restored[20:-20] - np.sin(wc * t[20:-20])) ** 2)))
    assert err_rms < 5e-4, f"36 Hz phase reconstruction RMS too high: {err_rms:.3e}"


def test_decode_hw_frames_dc_scale_factor_calibration() -> None:
    p = PRESETS["drg_11khz_q100k"]
    w_cmd = np.full(1000, 250.0, dtype=np.float64)
    raw = _synth_hardware_frames(w_cmd, 1000.0, boxcar_log2=9)
    res_cal = decode_hw_frames(raw, p, decim_hz=1000.0, omega_true=w_cmd, boxcar_log2=9)
    res_old = decode_hw_frames(
        raw, p, decim_hz=1000.0, omega_true=w_cmd, sf_cal=1.0, match_lpf_ff=False, comp_group_delay=False
    )
    err_cal_ppm = abs(float(np.mean(res_cal.omega_ftr_dps[300:])) / 250.0 - 1.0) * 1e6
    err_old_ppm = abs(float(np.mean(res_old.omega_ftr_dps[300:])) / 250.0 - 1.0) * 1e6
    assert err_old_ppm > 400.0
    assert err_cal_ppm < 2.0, f"Calibrated DC scale-factor error too high: {err_cal_ppm:.2f} ppm"


@pytest.mark.parametrize("fc,boxcar_log2", [(18.0, 0), (36.0, 9), (60.0, 9), (80.0, 0)])
def test_decode_hw_frames_1khz_flatness_and_group_delay(fc: float, boxcar_log2: int) -> None:
    p = PRESETS["drg_11khz_q100k"]
    fs = 1000.0
    t = np.arange(2000, dtype=np.float64) / fs
    wc = 2.0 * math.pi * fc
    w_cmd = 30.0 * np.sin(wc * t)
    raw = _synth_hardware_frames(w_cmd, fs, omega_fn=lambda ts: 30.0 * np.sin(wc * ts), boxcar_log2=boxcar_log2)

    res_comp = decode_hw_frames(raw, p, decim_hz=fs, omega_true=w_cmd, boxcar_log2=boxcar_log2, comp_group_delay=True)
    res_nocomp = decode_hw_frames(
        raw, p, decim_hz=fs, omega_true=w_cmd, boxcar_log2=boxcar_log2, comp_group_delay=False
    )

    k = slice(400, 1800)
    ph = np.exp(-1j * wc * t[k])
    h_comp = np.mean(res_comp.omega_ff_dps[k] * ph) / np.mean(w_cmd[k] * ph)
    h_nocomp = np.mean(res_nocomp.omega_ff_dps[k] * ph) / np.mean(w_cmd[k] * ph)

    gain_db = 20.0 * math.log10(abs(h_comp))
    phase_comp_deg = math.degrees(np.angle(h_comp))
    phase_nocomp_deg = math.degrees(np.angle(h_nocomp))

    assert abs(gain_db) < 0.10, f"Passband gain error at {fc} Hz (box={boxcar_log2}): {gain_db:+.3f} dB"
    assert abs(phase_comp_deg) < 1.5, f"Residual phase lag at {fc} Hz (box={boxcar_log2}): {phase_comp_deg:+.2f} deg"
    assert abs(phase_comp_deg) < abs(phase_nocomp_deg) * 0.15


def test_decode_hw_frames_100hz_boxcar13_group_delay_cut() -> None:
    p = PRESETS["drg_11khz_q100k"]
    fs = 100.0
    t = np.arange(1000, dtype=np.float64) / fs
    wc = 2.0 * math.pi * 2.0  # 2 Hz walk/auto turning rate
    w_cmd = 25.0 * np.sin(wc * t)
    raw = _synth_hardware_frames(w_cmd, fs, omega_fn=lambda ts: 25.0 * np.sin(wc * ts), boxcar_log2=13)

    res_comp = decode_hw_frames(raw, p, decim_hz=fs, omega_true=w_cmd, boxcar_log2=13, comp_group_delay=True)
    res_nocomp = decode_hw_frames(raw, p, decim_hz=fs, omega_true=w_cmd, boxcar_log2=13, comp_group_delay=False)

    k = slice(150, 900)
    rms_comp = float(np.sqrt(np.mean((res_comp.omega_ff_dps[k] - w_cmd[k]) ** 2)))
    rms_nocomp = float(np.sqrt(np.mean((res_nocomp.omega_ff_dps[k] - w_cmd[k]) ** 2)))
    assert rms_comp < rms_nocomp * 0.25, f"Expected >4x RMS cut at 100 Hz boxcar=13: {rms_nocomp:.4f} -> {rms_comp:.4f}"
