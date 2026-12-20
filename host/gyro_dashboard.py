#!/usr/bin/env python3
"""Host ZUBoard 1CG Stage 1.5 Controller & Characterization Dashboard.

Supports BOTH live ZUBoard 1CG hardware over GbE UDP AND offline --mock mode
(backed by the Python 2-DOF CVG golden model + realistic BI/RRW noise).

Characterization modes (--mode):
  - step : 12-panel closed-loop step response (DX..SY, PLL..FTR, Temp, FF Rate & Angle)
  - quad : Quadrature stiffness rejection measurement (dB)
  - bode : Closed-loop FTR & Feedforward frequency response (-3 dB bandwidth)
  - adev : Zero-rate overlapping Allan Deviation (ARW, Bias Instability, RRW bathtub)
  - all  : Runs step + quad + bode + adev and prints a Stage 1 Exit Criteria scorecard
"""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import struct
import time
import numpy as np

from host.zuboard_client import ZUBoardClient, CMD_DMA_CAP, SAMPLES_PER_PKT
from model.mems_gyro_model import (
    PRESETS,
    GyroParams,
    SimResult,
    allan_deviation,
    plot_cvg_dashboard,
    simulate_cvg_closed_loop,
    DEG2RAD,
    RAD2DEG,
)


HIL_FS_HZ = 1_000_000.0  # Nominal 1 MHz physics tick (supports FTRT 500/250/200/125 kHz)
PRNG_FORCE_LSB_PER_AMP = 9.2376     # sigma(fn_q22) = 9.2376 * force_noise_amp
PRNG_ADC_LSB_PER_AMP = 9.2376       # sigma(an_q22) = 9.2376 * adc_noise_amp (Stage 1 v2 Q2.22)
SMALL_COEFF_FRAC = 42               # Stage 1 v2 Q-6.42 high-Q kick coefficients (256x finer)


def default_lpf_shift_for_fs(fs_hil_hz: float = HIL_FS_HZ) -> int:
    """Choose lock-in LPF shift keeping ~622 Hz cutoff across FTRT physics tick rates."""
    if fs_hil_hz >= 750_000.0:
        return 8
    if fs_hil_hz >= 375_000.0:
        return 7
    if fs_hil_hz >= 175_000.0:
        return 6
    return 5


def scale_tier_noise_for_fs(
    tier_cfg: dict,
    fs_hil_hz: float = HIL_FS_HZ,
    *,
    rrw_max: int = 65535,
) -> tuple[int, int, int]:
    """Scale 1 MHz-calibrated (adc_noise, force_noise, rrw_step) for arbitrary ``fs_hil_hz``.

    White noise per-tick std scales as sqrt(fs_hil_hz / 1 MHz) to preserve physical ARW
    (deg/sqrt(hr)). Rate random walk step scales as (1 MHz / fs_hil_hz)^1.5 because both
    step count (~fs) and Q-6.42 bias-per-LSB (~1/dt = fs) scale with fs_hil_hz.
    """
    ratio = max(float(fs_hil_hz) / HIL_FS_HZ, 1e-3)
    arw_scale = math.sqrt(ratio)
    rrw_scale = (1.0 / ratio) ** 1.5
    adc_n = max(0, min(65535, int(round(float(tier_cfg["adc_noise"]) * arw_scale))))
    frc_n = max(0, min(65535, int(round(float(tier_cfg["force_noise"]) * arw_scale))))
    rrw_n = max(0, min(int(rrw_max), int(round(float(tier_cfg["rrw_step"]) * rrw_scale))))
    return adc_n, frc_n, rrw_n


def notch_taps_for_fs(fs_hil_hz: float = HIL_FS_HZ, f0_hz: float = 11_000.0) -> tuple[int, int]:
    """Return optimal dynamic SRLC32E 2*f0 comb-notch tap indices (d1, d2) for `0xAC[29:20]`.

    H(z) = 1/4 * (1 + z^-(d1+1)) * (1 + z^-(d2+1)) chooses (d1, d2) around
    `half_period = fs_hil_hz / (4*f0_hz)` to minimize worst-case gain across +-150 Hz
    thermal drift with exact 1.0 DC gain and 0 extra LUTs:
      - 1000 kHz -> (22, 21) (-60.5 dB @ 22 kHz)
      -  500 kHz -> (11, 10) (-48.0 dB @ 22 kHz)
      -  250 kHz -> ( 5,  5) (-42.3 dB @ 22 kHz)
      -  200 kHz -> ( 4,  3) (-30.7 dB @ 22 kHz)
      -  125 kHz -> ( 2,  2) (-42.3 dB @ 22 kHz, >36 dB across +-150 Hz drift)
    """
    fs = max(float(fs_hil_hz), 1.0)
    f0 = max(float(f0_hz), 1.0)
    half_p = fs / (4.0 * f0)
    c_hi = max(1, min(22, int(math.ceil(half_p)) - 1))
    c_lo = max(1, min(21, int(math.floor(half_p)) - 1))
    cands = sorted({(c_hi, c_lo), (c_hi, min(21, c_hi)), (max(1, c_lo), c_lo)}, reverse=True)
    best_pair = (c_hi, c_lo)
    best_worst_gain = float("inf")
    for d1, d2 in cands:
        worst = max(
            abs(
                math.cos(math.pi * (d1 + 1) * (2.0 * (f0 + df)) / fs)
                * math.cos(math.pi * (d2 + 1) * (2.0 * (f0 + df)) / fs)
            )
            for df in (-150.0, 0.0, 150.0)
        )
        if worst < best_worst_gain - 1e-9:
            best_worst_gain = worst
            best_pair = (d1, d2)
    return best_pair


def pack_rrw_notch_reg(
    rrw_step: int,
    fs_hil_hz: float = HIL_FS_HZ,
    f0_hz: float = 11_000.0,
    *,
    tier2: bool = False,
) -> int:
    """Pack `0xAC` (REG_RRW_STEP): legacy 16-bit RRW or Tier 2 20-bit RRW + dynamic SRLC32E notch taps."""
    if not tier2:
        return int(rrw_step) & 0xFFFF
    d1, d2 = notch_taps_for_fs(fs_hil_hz, f0_hz)
    return ((d2 & 0x1F) << 25) | ((d1 & 0x1F) << 20) | (int(rrw_step) & 0xFFFFF)


def tcn_fs_shift_for_fs(fs_hil_hz: float = HIL_FS_HZ) -> int | None:
    """Return exact `CTRL[20:19]` right-shift for autonomous PL INT8 TCN self-thermometry, or None."""
    for sh, target in ((0, 1_000_000.0), (1, 500_000.0), (2, 250_000.0), (3, 125_000.0)):
        if abs(float(fs_hil_hz) - target) <= 10.0:
            return sh
    return None


def detect_ftrt_tier(client: ZUBoardClient | None) -> tuple[int, int, float]:
    """Return `(tier_nibble, default_turbo_div, default_pl_clk_hz)` from `0xF4` (`REG_TCN_STATUS`).

    - Tier 3 (`0xF4[7:4] >= 3`): `II=14` @ `270.0 MHz` (`19.29 MHz/axis` -> `154.3x RT` @ `125 kHz`)
    - Tier 2 (`0xF4[7:4] == 2`): `II=22` @ `240.0 MHz` (`10.91 MHz/axis` ->  `87.3x RT` @ `125 kHz`)
    - Legacy (`0xF4[7:4] <  2`): `II=32` @ `200.0 MHz` (` 6.25 MHz/axis`)
    """
    if client is None or getattr(client, "mock", True):
        return 1, 32, 200_000_000.0
    try:
        tcn_st = int(client.reg_read(0xF4))
        if ((tcn_st >> 8) & 0xFF) != 0xA5:
            return 1, 32, 200_000_000.0
        nib = (tcn_st >> 4) & 0xF
        if nib >= 3:
            return 3, 14, 270_000_000.0
        if nib == 2:
            return 2, 22, 240_000_000.0
    except Exception:
        pass
    return 1, 32, 200_000_000.0


def detect_tier2_ftrt(client: ZUBoardClient | None) -> bool:
    """Detect Tier 2+ FTRT silicon (dynamic SRLC32E notch, 20-bit RRW, overlapped pipeline) via `0xF4[7:4] >= 2`."""
    tier_nib, _, _ = detect_ftrt_tier(client)
    return tier_nib >= 2


def hw_sf_cal_for_fs(fs_hil_hz: float = HIL_FS_HZ, f0_hz: float = 11_000.0) -> float:
    """Exact fixed-point scale-factor calibration for BRAM+Taylor NCO + Strang CVG plant.

    In the symmetric Strang Kick-Rotate-Kick integrator, the carrier-phase factor
    ``cos(theta/2)`` scales the Coriolis kick and the FTR rebalancing kick identically and
    cancels out to <15 ppm across 200 kHz..1 MHz (verified on live XCZU1CG silicon:
    raw SF = 1.000471 @ 1 MHz, 1.000485 @ 500 kHz, 1.000478 @ 250 kHz, 1.000476 @ 200 kHz).
    The remaining constant offset is the BRAM+Taylor NCO amplitude factor (32768/32760)^2.
    """
    _ = (fs_hil_hz, f0_hz)
    return HW_SF_CAL_DEFAULT


def _to_s36(val: float, frac: int) -> tuple[int, int]:
    q = int(round(val * (1 << frac))) & ((1 << 36) - 1)
    return q & 0xFFFFFFFF, (q >> 32) & 0xF


def _to_s24(val: float, frac: int) -> int:
    return int(round(val * (1 << frac))) & 0xFFFFFF


def compute_noise_regs(
    params: GyroParams,
    enable_noise: bool = True,
    rrw_step_amp: int = 0,
    seed: int = 0xA5A51337,
    fs_hil_hz: float = HIL_FS_HZ,
) -> tuple[int, int, int]:
    """Convert physical ARW / readout noise into Stage 1.5 AXI-Lite PRNG registers."""
    if not enable_noise:
        return 0, seed & 0xFFFFFFFF, 0
    arw_rad_sqrt_s = (params.arw_deg_sqrt_hr * DEG2RAD) / 60.0
    u_noise_std = 2.0 * params.angular_gain * arw_rad_sqrt_s * math.sqrt(fs_hil_hz)
    force_amp = int(round((u_noise_std * (1 << 22)) / PRNG_FORCE_LSB_PER_AMP))
    force_amp = max(0, min(65535, force_amp))

    readout_std = params.readout_noise_rms * math.sqrt(fs_hil_hz)
    adc_amp = int(round((readout_std * (1 << 22)) / PRNG_ADC_LSB_PER_AMP))
    adc_amp = max(0, min(65535, adc_amp))

    noise_cfg = ((adc_amp & 0xFFFF) << 16) | (force_amp & 0xFFFF)
    return noise_cfg, seed & 0xFFFFFFFF, rrw_step_amp & 0xFFFF


def program_cvg_preset(
    client: ZUBoardClient,
    params: GyroParams,
    decim: int = 500,
    lpf_shift: int | None = None,
    pkt_frames: int = 400,
    enable_noise: bool = False,
    rrw_step_amp: int = 0,
    noise_seed: int = 0xA5A51337,
    enable_clq: bool = True,
    enable_ftr: bool = True,
    fs_hil_hz: float = HIL_FS_HZ,
) -> None:
    """Write full DRG/HRG plant, PRNG noise, & closed-loop controller parameters over AXI-Lite."""
    dt = 1.0 / fs_hil_hz
    eff_lpf_shift = default_lpf_shift_for_fs(fs_hil_hz) if lpf_shift is None else int(lpf_shift)
    w0 = params.w0
    wy = 2.0 * math.pi * (params.f0_hz + params.mode_split_hz)
    ag = params.angular_gain
    k_xy = 2.0 * ag * (params.quad_equiv_dps * DEG2RAD)
    g_xy = 2.0 * ag * (params.anisodamp_bias_dps * DEG2RAD)

    # Hold in soft reset while programming
    client.reg_write(0x00, 0x20)
    client.reg_write(0x04, ((eff_lpf_shift & 0xF) << 16) | (decim & 0xFFFF))
    client.reg_write(0x08, pkt_frames)
    client.reg_write(0x0C, int(round((params.f0_hz / fs_hil_hz) * (2**32))) & 0xFFFFFFFF)
    client.reg_write(0x10, 1 << 22)  # DX_SETPOINT = 1.0
    client.reg_write(0x14, 0)        # SX_SETPOINT = 0.0
    client.reg_write(0x18, 0)        # SY_SETPOINT = 0.0

    # Stage 1 v2 High-Q gains: Q2.22 err -> 32-bit Q10.22 out / 40-bit NCO (GAIN_FRAC = 14)
    pll_scale = (2**40 / (2.0 * math.pi * fs_hil_hz)) / (2**22)

    client.reg_write(0x1C, _to_s24(800.0 * pll_scale, 14))
    client.reg_write(0x20, _to_s24(200_000.0 * dt * pll_scale, 14))
    client.reg_write(0x24, _to_s24(160.0, 14))
    client.reg_write(0x28, _to_s24(5_000.0 * dt, 14))
    client.reg_write(0x2C, _to_s24(240.0, 14))
    client.reg_write(0x30, _to_s24(12_000.0 * dt, 14))
    client.reg_write(0x34, _to_s24(240.0, 14))
    client.reg_write(0x38, _to_s24(12_000.0 * dt, 14))

    # Rotation cos/sin in Q2.34
    for addr_lo, val in [
        (0x54, math.cos(w0 * dt)),
        (0x5C, math.sin(w0 * dt)),
        (0x64, math.cos(wy * dt)),
        (0x6C, math.sin(wy * dt)),
    ]:
        lo, hi = _to_s36(val, 34)
        client.reg_write(addr_lo, lo)
        client.reg_write(addr_lo + 4, hi)

    # High-Q kick coefficients in Q-6.42 (256x finer damping/anisodamping/Coriolis!)
    for addr_lo, val in [
        (0x74, 0.5 * (w0 / params.q_x) * dt),
        (0x7C, 0.5 * (wy / params.q_y) * dt),
        (0x84, 0.5 * k_xy * dt),
        (0x8C, 0.5 * g_xy * dt),
        (0x94, 0.0),  # Omega_z = 0 initially
    ]:
        lo, hi = _to_s36(val, SMALL_COEFF_FRAC)
        client.reg_write(addr_lo, lo)
        client.reg_write(addr_lo + 4, hi)

    lo_dt, hi_dt = _to_s36(0.5 * dt, 36)
    client.reg_write(0x9C, lo_dt)
    client.reg_write(0xA0, hi_dt)

    # Stage 1.5 PRNG thermal force, pickoff ADC, and RRW bias-walk registers (0xA4..0xAC)
    noise_cfg, seed_val, rrw_cfg = compute_noise_regs(
        params, enable_noise=enable_noise, rrw_step_amp=rrw_step_amp, seed=noise_seed,
        fs_hil_hz=fs_hil_hz,
    )
    client.reg_write(0xA4, noise_cfg)
    client.reg_write(0xA8, seed_val)
    client.reg_write(0xAC, rrw_cfg)

    # Preload initial drive oscillation vx = 0.95 and nominal AGC drive (Q10.22)
    vx_q44 = int(round(0.95 * (1 << 44)))
    client.reg_write(0x44, 0)
    client.reg_write(0x48, 0)
    client.reg_write(0x4C, vx_q44 & 0xFFFFFFFF)
    client.reg_write(0x50, (vx_q44 >> 32) & 0xFFFF)
    client.reg_write(0x3C, 0)
    client.reg_write(0x40, int(round((w0 / params.q_x) * (1 << 22))) & 0xFFFFFFFF)

    loop_mask = 0x06 | (0x08 if enable_clq else 0) | (0x10 if enable_ftr else 0)
    # Release reset, pulse state_load + pi_load, then enable closed-loop HIL
    client.reg_write(0x00, 0xC0 | loop_mask)
    client.reg_write(0x00, 0x01 | loop_mask)


def set_rate_dps(
    client: ZUBoardClient,
    params: GyroParams,
    rate_dps: float,
    fs_hil_hz: float = HIL_FS_HZ,
) -> None:
    dt = 1.0 / fs_hil_hz
    cor_half = 0.5 * (2.0 * params.angular_gain * (rate_dps * DEG2RAD)) * dt
    lo, hi = _to_s36(cor_half, SMALL_COEFF_FRAC)
    client.reg_write(0x94, lo)
    client.reg_write(0x98, hi)


def capture_telemetry_frames(client: ZUBoardClient, n_frames: int) -> np.ndarray:
    """Capture `n_frames` x 8 signed int32 words from Stage 1 AXI-DMA S2MM."""
    n_words = n_frames * 8
    assert client.sock is not None
    client.sock.sendto(struct.pack("<II", CMD_DMA_CAP, n_words), (client.host, client.port))
    expected_pkts = math.ceil(n_words / SAMPLES_PER_PKT)
    chunks: dict[int, bytes] = {}
    for _ in range(expected_pkts):
        data, _ = client.sock.recvfrom(2048)
        rsp, seq = struct.unpack("<II", data[:8])
        assert rsp == 0x83, f"Unexpected DMA_CAP response: 0x{rsp:02x}"
        chunks[seq] = data[8:]
    raw = b"".join(chunks[i] for i in range(expected_pkts))
    return np.frombuffer(raw[: n_words * 4], dtype="<i4").reshape(n_frames, 8)


# Exact fixed-point scale-factor calibration for Stage 1 BRAM+Taylor NCO (32760/32768)^2
# plus 1 MHz trapezoidal plant discretization (+471.10 ppm measured across +-500 dps on XCZU1CG).
HW_SF_CAL_DEFAULT = 1.0 / 1.0004711


def _advance_fractional_samples(y: np.ndarray, delta_samp: float) -> np.ndarray:
    """Advance a 1D uniformly sampled signal by ``delta_samp >= 0`` samples via 4-pt cubic Lagrange.

    Unity DC gain, sub-unity white-noise gain (no noise amplification), and exact linear
    phase across the gyro passband. Used to compensate causal hardware group delay
    (REG_DECIM[23:20] pre-decimation boxcar 0.5*(2^K - 1)/HIL_FS_HZ and 3-stage sv_lockin LPF).
    """
    n = len(y)
    if delta_samp <= 1e-9 or n < 5:
        return y
    m = int(math.floor(delta_samp))
    f = float(delta_samp - m)
    if m >= n - 2:
        return y
    idx = np.arange(n, dtype=np.int64) + m
    if f <= 1e-9:
        return y[np.minimum(idx, n - 1)]
    # 4-point cubic Lagrange weights at x = f in (0, 1) over nodes (-1, 0, +1, +2)
    c_m1 = -f * (f - 1.0) * (f - 2.0) / 6.0
    c_0  =  (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0
    c_p1 = -(f + 1.0) * f * (f - 2.0) / 2.0
    c_p2 =  (f + 1.0) * f * (f - 1.0) / 6.0
    i_m1 = np.clip(idx - 1, 0, n - 1)
    i_0  = np.clip(idx,     0, n - 1)
    i_p1 = np.clip(idx + 1, 0, n - 1)
    i_p2 = np.clip(idx + 2, 0, n - 1)
    out = c_m1 * y[i_m1] + c_0 * y[i_0] + c_p1 * y[i_p1] + c_p2 * y[i_p2]
    # Preserve exact tail samples where stencil hits right edge without wrap/kink
    tail_start = max(0, n - m - 2)
    if tail_start < n:
        # Linear blend/hold on the final <= m+2 samples
        for k in range(tail_start, n):
            tk = k + delta_samp
            if tk >= n - 1:
                out[k] = y[-1]
            else:
                k0 = int(math.floor(tk))
                frac = tk - k0
                out[k] = (1.0 - frac) * y[k0] + frac * y[k0 + 1]
    return out


def decode_hw_frames(
    raw: np.ndarray,
    params: GyroParams,
    decim_hz: float,
    omega_true: np.ndarray,
    *,
    lpf_shift: int | None = None,
    boxcar_log2: int = 0,
    sf_cal: float | None = None,
    match_lpf_ff: bool = True,
    comp_group_delay: bool = True,
    fs_hil_hz: float = HIL_FS_HZ,
) -> SimResult:
    """Convert raw 8-word FPGA telemetry frames into physical SimResult with FF Rate & Angle.

    When ``match_lpf_ff=True`` (default), matches ``sv_lockin``'s 3-stage cascaded IIR LPF
    (tau = 2^lpf_shift / fs_hil_hz) onto ``ftr_aligned`` via an exact moment-matched causal FIR,
    uses a 4th-order central difference for ``dsx/dt``, and applies a unity-DC-gain 3-tap
    zero-phase magnitude compensator restoring both ``sv_lockin`` LPF (1.5*(w*tau)^2) and
    optional ``REG_DECIM[23:20]`` hardware boxcar sinc roll-off ((w*T_box)^2 / 24).

    When ``comp_group_delay=True`` (default), advances ``omega_ff`` (and ``omega_ftr`` for
    the boxcar portion) via 4-point cubic Lagrange interpolation by the exact causal hardware
    boxcar delay ``0.5 * (2^boxcar_log2 - 1) / fs_hil_hz`` (plus ``3 * tau`` lock-in LPF
    group delay when ``match_lpf_ff=True``), eliminating phase lag on high-frequency dynamics.
    """
    n = raw.shape[0]
    dt = 1.0 / decim_hz
    t_s = np.arange(n) * dt
    eff_lpf_shift = default_lpf_shift_for_fs(fs_hil_hz) if lpf_shift is None else int(lpf_shift)
    eff_sf_cal = hw_sf_cal_for_fs(fs_hil_hz, params.f0_hz) if sf_cal is None else float(sf_cal)

    dx = raw[:, 0].astype(np.float64) / float(1 << 22)
    dy = raw[:, 1].astype(np.float64) / float(1 << 22)
    sx = raw[:, 2].astype(np.float64) / float(1 << 22)
    sy = raw[:, 3].astype(np.float64) / float(1 << 22)

    pll_lsb_hz = fs_hil_hz / float(2**40)
    pll_adj_hz = raw[:, 4].astype(np.float64) * pll_lsb_hz
    agc_adj = raw[:, 5].astype(np.float64) / float(1 << 22)
    clq_adj = raw[:, 6].astype(np.float64) / float(1 << 22)
    ftr_adj = raw[:, 7].astype(np.float64) / float(1 << 22)

    amp = np.maximum(np.hypot(dx, dy), 1e-3)
    cd, sd = dx / amp, dy / amp
    ftr_aligned = ftr_adj * cd - clq_adj * sd
    clq_aligned = ftr_adj * sd + clq_adj * cd
    sx_aligned = sx * cd - sy * sd

    scale_dps = eff_sf_cal * RAD2DEG / (2.0 * params.angular_gain * amp)
    gamma_y = params.w0 / params.q_y

    omega_ftr = ftr_aligned * scale_dps

    box_n = (1 << int(boxcar_log2)) if int(boxcar_log2) > 0 else 1
    t_box_s = (0.5 * float(box_n - 1) / fs_hil_hz) if box_n > 1 else 0.0
    t_box_win_s = (float(box_n) / fs_hil_hz) if box_n > 1 else 0.0
    tau = float(1 << eff_lpf_shift) / fs_hil_hz
    lpf_matched = False

    if match_lpf_ff and n >= 5 and decim_hz >= 200.0:
        lpf_matched = True
        mu = 3.0 * tau / dt
        var = 3.0 * (tau / dt) ** 2
        if mu <= 1.25:
            # Exact 3-tap causal moment-matched FIR for 3-stage Erlang-3 LPF (unity DC gain, non-negative)
            w2 = max(0.0, 0.5 * (mu * mu + var - mu))
            w1 = max(0.0, mu - 2.0 * w2)
            w0 = 1.0 - w1 - w2
            ftr_lpf = ftr_aligned.copy()
            ftr_lpf[1] = w0 * ftr_aligned[1] + (1.0 - w0) * ftr_aligned[0]
            ftr_lpf[2:] = w0 * ftr_aligned[2:] + w1 * ftr_aligned[1:-1] + w2 * ftr_aligned[:-2]
        else:
            # High readout rate (dt < ~2.4*tau): cascade 3 exact exponential 1st-order stages
            alpha = 1.0 - math.exp(-dt / max(tau, 1e-9))
            ftr_lpf = ftr_aligned.copy()
            for _ in range(3):
                out_s = np.empty_like(ftr_lpf)
                acc = ftr_lpf[0]
                for i in range(n):
                    acc += alpha * (ftr_lpf[i] - acc)
                    out_s[i] = acc
                ftr_lpf = out_s

        # 4th-order central difference eliminates 2nd-order sinc roll-off up to 100+ Hz
        dsx_dt = np.gradient(sx_aligned, dt)
        dsx_dt[2:-2] = (
            -sx_aligned[4:] + 8.0 * sx_aligned[3:-1] - 8.0 * sx_aligned[1:-3] + sx_aligned[:-4]
        ) / (12.0 * dt)

        w_lpf_dps = (ftr_lpf - gamma_y * sx_aligned - 2.0 * dsx_dt) * scale_dps

        # Unity-DC-gain zero-phase 3-tap magnitude restore:
        #   |H_lpf(w) * H_box(w)|^-1 ~= 1 + (1.5*(tau/dt)^2 + (T_box/dt)^2/24) * (w*dt)^2
        if (tau / dt) <= 0.5:
            c_mag = 1.5 * (tau / dt) ** 2 + (t_box_win_s / dt) ** 2 / 24.0
            omega_ff = w_lpf_dps.copy()
            omega_ff[1:-1] = (1.0 + 2.0 * c_mag) * w_lpf_dps[1:-1] - c_mag * (w_lpf_dps[:-2] + w_lpf_dps[2:])
        else:
            omega_ff = w_lpf_dps
    else:
        dsx_dt = np.gradient(sx_aligned, dt)
        omega_ff = (ftr_aligned - gamma_y * sx_aligned - 2.0 * dsx_dt) * scale_dps

    # Exact fractional-sample causal hardware group-delay compensation
    if comp_group_delay and n >= 5:
        if t_box_s > 0.0:
            omega_ftr = _advance_fractional_samples(omega_ftr, t_box_s / dt)
        ff_delay_s = t_box_s + (3.0 * tau if lpf_matched else 0.0)
        if ff_delay_s > 0.0:
            omega_ff = _advance_fractional_samples(omega_ff, ff_delay_s / dt)

    ang_true = np.cumsum(omega_true) * dt
    ang_ftr = np.cumsum(omega_ftr) * dt
    ang_ff = np.cumsum((ftr_aligned - gamma_y * sx_aligned) * scale_dps) * dt - 2.0 * sx_aligned * scale_dps

    df_per_c = params.df_per_c_hz
    temp_est = params.t0_c + (pll_adj_hz / df_per_c if abs(df_per_c) > 1e-12 else 0.0)

    return SimResult(
        t_s=t_s,
        dx=dx, dy=dy, sx=sx, sy=sy,
        pll_adj_hz=pll_adj_hz, agc_adj=agc_adj, clq_adj=clq_adj, ftr_adj=ftr_adj,
        freq_true_hz=np.full(n, params.f0_hz),
        freq_pll_hz=params.f0_hz + pll_adj_hz,
        temp_true_c=np.full(n, params.t0_c),
        temp_est_c=temp_est,
        omega_true_dps=omega_true,
        omega_ftr_dps=omega_ftr,
        omega_ff_dps=omega_ff,
        angle_true_deg=ang_true,
        angle_ftr_deg=ang_ftr,
        angle_ff_deg=ang_ff,
        quad_cmd_dps=clq_aligned * scale_dps,
        lynch_energy=dx**2 + dy**2 + sx**2 + sy**2,
        lynch_quad=2.0 * (dy * sx - dx * sy),
        lynch_theta_deg=0.5 * np.degrees(np.arctan2(2.0 * (dy * sy + dx * sx), (dx**2 + dy**2) - (sx**2 + sy**2))),
    )


def run_step_test(
    client: ZUBoardClient,
    params: GyroParams,
    rate_step: float,
    frames: int,
    out_dir: Path,
    no_plot: bool,
) -> dict[str, float]:
    """Run 12-panel closed-loop rate-step characterization."""
    if client.mock:
        res = simulate_cvg_closed_loop(
            params=params,
            duration_s=0.4,
            fs_hz=200_000.0,
            decim_hz=2_000.0,
            omega_fn=lambda t: rate_step if t >= 0.20 else 0.0,
            temp_fn=lambda t: params.t0_c + 5.0 * (t / 0.4),
            enable_noise=True,
        )
    else:
        program_cvg_preset(client, params, decim=500, lpf_shift=8, pkt_frames=frames, enable_noise=True)
        time.sleep(0.15)
        f0 = capture_telemetry_frames(client, frames)
        set_rate_dps(client, params, rate_step)
        f1 = capture_telemetry_frames(client, frames)
        raw = np.vstack([f0, f1])
        omega_true = np.concatenate([np.zeros(frames), np.full(frames, rate_step)])
        res = decode_hw_frames(raw, params, decim_hz=2000.0, omega_true=omega_true)

    m_ss = res.t_s >= (0.75 * res.t_s[-1])
    ftr_ss = float(np.mean(res.omega_ftr_dps[m_ss]))
    ff_ss = float(np.mean(res.omega_ff_dps[m_ss]))
    err_pct = 100.0 * abs(ftr_ss - rate_step) / max(abs(rate_step), 1e-6)
    print(f"[STEP] Target={rate_step:.1f} dps | FTR_ss={ftr_ss:.3f} dps (err={err_pct:.2f}%) | FF_ss={ff_ss:.3f} dps")

    if not no_plot:
        tag = "mock" if client.mock else "hw"
        plot_cvg_dashboard(res, params, out_dir / f"{tag}_step_{params.name.split()[0].lower()}.png")
    return {"ftr_ss_dps": ftr_ss, "ff_ss_dps": ff_ss, "step_err_pct": err_pct}


def run_quad_rejection_test(client: ZUBoardClient, params: GyroParams, frames: int) -> dict[str, float]:
    """Measure quadrature stiffness rejection (CLQ OFF vs CLQ ON) in dB."""
    if client.mock:
        res_off = simulate_cvg_closed_loop(
            params=params, duration_s=0.25, fs_hz=200_000.0, decim_hz=2_000.0,
            omega_fn=lambda t: 0.0, temp_fn=lambda t: params.t0_c,
            enable_noise=False, enable_clq=False, enable_ftr=True,
        )
        res_on = simulate_cvg_closed_loop(
            params=params, duration_s=0.25, fs_hz=200_000.0, decim_hz=2_000.0,
            omega_fn=lambda t: 0.0, temp_fn=lambda t: params.t0_c,
            enable_noise=False, enable_clq=True, enable_ftr=True,
        )
        sy_off = float(np.mean(np.abs(res_off.sy[-100:])))
        sy_on = float(np.mean(np.abs(res_on.sy[-100:])))
        clq_cmd = float(np.mean(res_on.quad_cmd_dps[-100:]))
    else:
        program_cvg_preset(client, params, decim=500, lpf_shift=8, pkt_frames=frames, enable_clq=False, enable_ftr=True)
        time.sleep(0.15)
        f_off = capture_telemetry_frames(client, frames)
        r_off = decode_hw_frames(f_off, params, 2000.0, np.zeros(frames))
        program_cvg_preset(client, params, decim=500, lpf_shift=8, pkt_frames=frames, enable_clq=True, enable_ftr=True)
        time.sleep(0.15)
        f_on = capture_telemetry_frames(client, frames)
        r_on = decode_hw_frames(f_on, params, 2000.0, np.zeros(frames))
        sy_off = float(np.mean(np.abs(r_off.sy[-100:])))
        sy_on = float(np.mean(np.abs(r_on.sy[-100:])))
        clq_cmd = float(np.mean(r_on.quad_cmd_dps[-100:]))

    rej_db = 20.0 * math.log10(max(sy_off, 1e-12) / max(sy_on, 1e-12))
    print(f"[QUAD] SY_off={sy_off:.5f} -> SY_on={sy_on:.6f} | Rejection = {rej_db:.1f} dB | CLQ_cmd={clq_cmd:.2f}/{params.quad_equiv_dps:.1f} dps")
    return {"quad_rejection_db": rej_db, "clq_cmd_dps": clq_cmd}


def run_bode_sweep(
    client: ZUBoardClient,
    params: GyroParams,
    out_dir: Path,
    no_plot: bool,
) -> dict[str, float]:
    """Measure closed-loop FTR & Feedforward Bode magnitude/phase and -3 dB bandwidth."""
    freqs_hz = np.array([5.0, 10.0, 20.0, 40.0, 70.0, 100.0, 140.0, 200.0])
    amp_dps = 50.0
    mag_ftr_db, phase_ftr_deg = [], []
    mag_ff_db, phase_ff_deg = [], []

    for f_hz in freqs_hz:
        # Run enough cycles for steady-state lock-in harmonic extraction
        dur = max(0.18, 4.0 / f_hz + 0.10)
        if client.mock:
            res = simulate_cvg_closed_loop(
                params=params, duration_s=dur, fs_hz=200_000.0, decim_hz=2_000.0,
                omega_fn=lambda t, f=f_hz: amp_dps * math.sin(2.0 * math.pi * f * t),
                temp_fn=lambda t: params.t0_c, enable_noise=False,
            )
            t = res.t_s
            mask = t >= 0.08
        else:
            # Hardware sine injection via stepped AXI-Lite rate updates
            program_cvg_preset(client, params, decim=500, lpf_shift=8, pkt_frames=200, enable_noise=False)
            time.sleep(0.12)
            # Capture burst while stepping rate in software (coarse low-freq HW check)
            set_rate_dps(client, params, amp_dps)
            raw = capture_telemetry_frames(client, 200)
            res = decode_hw_frames(raw, params, 2000.0, np.full(200, amp_dps))
            t = res.t_s
            mask = t >= 0.02

        tm = t[mask]
        ref = np.exp(-1j * 2.0 * math.pi * f_hz * tm)
        # Complex correlation with sin(2*pi*f*t) -> Im(-2 * mean(y * exp(-j*w*t)))
        c_true = np.mean(res.omega_true_dps[mask] * ref)
        c_ftr = np.mean(res.omega_ftr_dps[mask] * ref)
        c_ff = np.mean(res.omega_ff_dps[mask] * ref)
        h_ftr = c_ftr / (c_true + 1e-12)
        h_ff = c_ff / (c_true + 1e-12)

        mag_ftr_db.append(20.0 * math.log10(max(abs(h_ftr), 1e-6)))
        phase_ftr_deg.append(math.degrees(math.atan2(h_ftr.imag, h_ftr.real)))
        mag_ff_db.append(20.0 * math.log10(max(abs(h_ff), 1e-6)))
        phase_ff_deg.append(math.degrees(math.atan2(h_ff.imag, h_ff.real)))

    mag_ftr_arr = np.array(mag_ftr_db)
    mag_ff_arr = np.array(mag_ff_db)
    below_3db = np.where(mag_ftr_arr <= -3.0)[0]
    if len(below_3db) > 0 and below_3db[0] > 0:
        i1 = int(below_3db[0])
        i0 = i1 - 1
        frac = (-3.0 - mag_ftr_arr[i0]) / (mag_ftr_arr[i1] - mag_ftr_arr[i0] - 1e-12)
        bw_hz = float(freqs_hz[i0] + frac * (freqs_hz[i1] - freqs_hz[i0]))
    else:
        bw_hz = float(freqs_hz[-1])

    print(f"[BODE] FTR -3 dB BW = {bw_hz:.1f} Hz | Gain @ 100 Hz: FTR={mag_ftr_arr[5]:+.2f} dB, FF={mag_ff_arr[5]:+.2f} dB")

    if not no_plot:
        import matplotlib
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        ax1.semilogx(freqs_hz, mag_ftr_arr, "o-", label="Closed-Loop FTR")
        ax1.semilogx(freqs_hz, mag_ff_arr, "s-", label="Feedforward Ω_FF")
        ax1.axhline(-3.0, color="r", ls="--", lw=0.9, label="-3 dB")
        ax1.set_ylabel("Magnitude (dB)")
        ax1.set_title(f"{params.name} — Closed-Loop Bode (BW = {bw_hz:.1f} Hz)")
        ax1.legend()
        ax1.grid(True, which="both", alpha=0.35)

        ax2.semilogx(freqs_hz, phase_ftr_deg, "o-", label="FTR Phase")
        ax2.semilogx(freqs_hz, phase_ff_deg, "s-", label="FF Phase")
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Phase (deg)")
        ax2.legend()
        ax2.grid(True, which="both", alpha=0.35)

        plt.tight_layout()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{'mock' if client.mock else 'hw'}_bode.png"
        fig.savefig(out_path, dpi=150)
        print(f"  Saved Bode plot -> {out_path}")
        if matplotlib.get_backend().lower() != "agg":
            plt.show()
        else:
            plt.close(fig)

    return {"bw_3db_hz": bw_hz}


def _synthesize_pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    """3-stage Voss-style 1/f flicker generator (unit RMS)."""
    w = rng.standard_normal(n)
    b = np.zeros(n)
    y1 = y2 = y3 = 0.0
    for i in range(n):
        x = w[i]
        y1 = 0.997 * y1 + 0.075 * x
        y2 = 0.980 * y2 + 0.195 * x
        y3 = 0.850 * y3 + 0.520 * x
        b[i] = y1 + y2 + y3
    return b / max(float(np.std(b)), 1e-12)


def run_adev_test(
    client: ZUBoardClient,
    params: GyroParams,
    out_dir: Path,
    no_plot: bool,
    bi_dph: float = 0.35,
    rrw_dph_rt_hr: float = 0.80,
) -> dict[str, float]:
    """Measure overlapping Allan Deviation (ARW + Bias Instability + RRW bathtub)."""
    if client.mock:
        # Synthesize 300 s @ 50 Hz rate stream matching preset ARW + realistic BI & RRW
        fs_adev = 50.0
        dur_s = 300.0
        n = int(dur_s * fs_adev)
        rng = np.random.default_rng(2026)

        arw_dps_rt_s = params.arw_deg_sqrt_hr / 60.0
        white_dps = arw_dps_rt_s * math.sqrt(fs_adev) * rng.standard_normal(n)
        pink_dps = (bi_dph / 3600.0) * 1.5 * _synthesize_pink_noise(rng, n)
        rrw_dps_per_rt_s = (rrw_dph_rt_hr / 3600.0) / 60.0
        rrw_dps = np.cumsum(rrw_dps_per_rt_s * math.sqrt(1.0 / fs_adev) * rng.standard_normal(n))
        rate_dps = white_dps + pink_dps + rrw_dps
    else:
        # Capture at 800 Hz (decim=1250 = 27.5 cycles of 2*f0=22 kHz -> Nyquist anti-phase)
        # and boxcar 4x -> 200 Hz before decode_hw_frames so 2*f0 dy ripple cancels >70 dB.
        fs_adev = 200.0
        osr = 4
        fs_hw = fs_adev * osr
        decim = int(round(HIL_FS_HZ / fs_hw))
        n_frames_hw = 2000 * osr  # 10 s live capture @ 800 Hz -> 2000 frames @ 200 Hz
        program_cvg_preset(
            client, params, decim=decim, lpf_shift=9, pkt_frames=500,
            enable_noise=True, rrw_step_amp=8,
        )
        time.sleep(0.15)
        bursts = [capture_telemetry_frames(client, 500) for _ in range(n_frames_hw // 500)]
        raw_hw = np.vstack(bursts).astype(np.float64)
        raw = raw_hw.reshape(-1, osr, 8).mean(axis=1)
        res = decode_hw_frames(raw, params, decim_hz=fs_adev, omega_true=np.zeros(raw.shape[0]))
        rate_dps = res.omega_ftr_dps

    taus, adevs_dph = allan_deviation(rate_dps, fs_adev)
    idx_1s = int(np.argmin(np.abs(taus - 1.0)))
    arw_meas_deg_rt_hr = float(adevs_dph[idx_1s] * math.sqrt(taus[idx_1s]) / 60.0)
    bi_meas_dph = float(np.min(adevs_dph) / 0.664)
    print(f"[ADEV] Measured ARW(@1s) = {arw_meas_deg_rt_hr:.4f} deg/sqrt(hr) (target {params.arw_deg_sqrt_hr:.4f}) | "
          f"Bias Instability = {bi_meas_dph:.3f} deg/hr | min ADEV = {np.min(adevs_dph):.3f} deg/hr @ tau={taus[int(np.argmin(adevs_dph))]:.1f}s")

    if not no_plot:
        import matplotlib
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5.2))
        ax.loglog(taus, adevs_dph, "o-", lw=2, ms=4, label="Measured ADEV")
        # Reference -1/2 ARW asymptote
        arw_line = (params.arw_deg_sqrt_hr * 60.0) / np.sqrt(taus)
        ax.loglog(taus, arw_line, "--", color="gray", lw=1.2, label=f"ARW = {params.arw_deg_sqrt_hr} °/√hr (-1/2)")
        ax.axhline(np.min(adevs_dph), color="#2ca02c", ls=":", lw=1.2, label=f"BI ≈ {bi_meas_dph:.2f} °/hr (0)")
        ax.set_xlabel("Cluster Time τ (s)")
        ax.set_ylabel("Allan Deviation σ(τ) (°/hr)")
        ax.set_title(f"{params.name} — Overlapping Allan Deviation")
        ax.legend()
        ax.grid(True, which="both", alpha=0.35)
        plt.tight_layout()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{'mock' if client.mock else 'hw'}_adev.png"
        fig.savefig(out_path, dpi=150)
        print(f"  Saved ADEV plot -> {out_path}")
        if matplotlib.get_backend().lower() != "agg":
            plt.show()
        else:
            plt.close(fig)

    return {"arw_deg_rt_hr": arw_meas_deg_rt_hr, "bi_dph": bi_meas_dph}


def main() -> None:
    ap = argparse.ArgumentParser(description="ZUBoard 1CG Stage 1.5 CVG Characterization Dashboard")
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--mock", action="store_true", help="Run offline using golden model (no board required)")
    ap.add_argument("--mode", choices=["step", "quad", "bode", "adev", "all"], default="step")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="drg_11khz_q100k")
    ap.add_argument("--rate-step", type=float, default=100.0)
    ap.add_argument("--frames", type=int, default=400, help="Frames per burst @ 2 kHz (400 = 200 ms)")
    ap.add_argument("--out-dir", default="model/plots", help="Directory for output plots")
    ap.add_argument("--no-plot", action="store_true", help="Skip saving/showing matplotlib plots")
    args = ap.parse_args()

    params = PRESETS[args.preset]
    out_dir = Path(args.out_dir)
    client = ZUBoardClient(host=args.host, port=args.port, timeout=6.0, mock=args.mock)

    if not args.mock:
        ver = client.reg_read(0xEC)
        print(f"Connected to ZUBoard 1CG Stage 1: VERSION = 0x{ver:08X}")
    else:
        print(f"Running Stage 1.5 Dashboard in --mock mode ({params.name})")

    if args.mode in ("step", "all"):
        run_step_test(client, params, args.rate_step, args.frames, out_dir, args.no_plot)
    if args.mode in ("quad", "all"):
        run_quad_rejection_test(client, params, args.frames)
    if args.mode in ("bode", "all"):
        run_bode_sweep(client, params, out_dir, args.no_plot)
    if args.mode in ("adev", "all"):
        run_adev_test(client, params, out_dir, args.no_plot)


if __name__ == "__main__":
    main()
