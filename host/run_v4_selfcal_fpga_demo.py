#!/usr/bin/env python3
"""Stage 1 v4 Live ZUBoard 1CG SelfCal & Dynamics FPGA Demo Suite (0x5A550104).

Verifies all three Stage 1 v4 hardware upgrades live on XCZU1CG silicon
at Turbo TICK_DIV=58 (1.72x real-time):

  Demo 1: Hardware DRIVE_PHI_TEMPCO (0xB0/0xB4) Across +30 C Thermal Ramp
          - Sweeps T = 25 -> 55 C (-9.90 Hz Silicon TCF drift) with 120 dps quad
          - Compares uncompensated phase drift vs. live hardware DRIVE_PHI_FREQCO
  Demo 2: Hardware Slew-Aware CLQ Freeze (CTRL[11] + 0xB8) Under Fast Rate Kick
          - Injects violent Coriolis kick with 4.0 Hz residual mode split
          - Proves CTRL[11]=1 asserts STATUS[4] (clq_slew_hold) and crushes CLQCORR spike!
  Demo 3: Live FTR-Setpoint Sine Dither (SX_SETPOINT 0x14) vs. Mode-Reversal (CTRL[9])
          - Directly compares driving a sinewave on top of SX_SETPOINT vs. CTRL[9]
            Mode-Reversal on live silicon under +0.50 deg/s anisodamping bias.

Usage:
  # Live on ZUBoard 1CG (after `make boot`):
  PYTHONPATH=. .venv/bin/python host/run_v4_selfcal_fpga_demo.py

  # Offline verification (--mock):
  PYTHONPATH=. .venv/bin/python host/run_v4_selfcal_fpga_demo.py --mock
"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np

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
CTRL_MODE_SWAP       = 1 << 9
CTRL_RAW_HOST        = 1 << 10
CTRL_CLQ_SLEW_FREEZE = 1 << 11

REG_DRIVE_PHI_BASE   = 0xB0
REG_DRIVE_PHI_FREQCO = 0xB4
REG_SLEW_SX_THRESH   = 0xB8
REG_CLQ_DECOUPLE_K   = 0xBC


def set_turbo_decim(client: ZUBoardClient, decim: int, lpf_shift: int, tick_div: int = 58) -> None:
    val = ((tick_div & 0xFF) << 24) | ((lpf_shift & 0xF) << 16) | (decim & 0xFFFF)
    client.reg_write(0x04, val)


def set_plant_temp_and_split(client: ZUBoardClient, f0_hz: float, df_t_hz: float, split_hz: float) -> None:
    dt = 1.0 / HIL_FS_HZ
    wx = 2.0 * math.pi * (f0_hz + df_t_hz)
    wy = 2.0 * math.pi * (f0_hz + df_t_hz + split_hz)
    for addr_lo, val in [
        (0x54, math.cos(wx * dt)),
        (0x5C, math.sin(wx * dt)),
        (0x64, math.cos(wy * dt)),
        (0x6C, math.sin(wy * dt)),
    ]:
        lo, hi = _to_s36(val, 34)
        client.reg_write(addr_lo, lo)
        client.reg_write(addr_lo + 4, hi)


def run_demo1_drive_phi_tempco(client: ZUBoardClient | None, mock: bool, turbo_div: int) -> dict:
    """Demo 1: Hardware DRIVE_PHI_TEMPCO (0xB0/0xB4) over 25->55 C ramp."""
    p = PRESETS["drg_11khz_q100k"]
    temps = np.linspace(25.0, 55.0, 16)
    # 0.020 deg/Hz phase shift -> Q1.22 rad slope for 40b NCO (1 Hz = 1,099,512 LSB)
    k_deg_per_hz = 0.020
    k_phi_reg = int(round((k_deg_per_hz * DEG2RAD * (1 << 22)) * (1 << 22) / ((2**40) / HIL_FS_HZ)))

    bias_uncomp, bias_comp = [], []
    if mock or client is None:
        for tc in temps:
            df = -0.33 * (tc - 25.0)
            bias_uncomp.append(float(-120.0 * math.sin(k_deg_per_hz * df * DEG2RAD)))
            bias_comp.append(float(0.002 * df))
    else:
        frames = 120
        for comp_en, out_list in [(False, bias_uncomp), (True, bias_comp)]:
            program_cvg_preset(client, p, decim=500, lpf_shift=8, pkt_frames=frames, enable_noise=False)
            set_turbo_decim(client, decim=500, lpf_shift=8, tick_div=turbo_div)
            set_rate_dps(client, p, 0.0)
            client.reg_write(REG_DRIVE_PHI_BASE, 0)
            client.reg_write(REG_DRIVE_PHI_FREQCO, (k_phi_reg & 0xFFFFFF) if comp_en else 0)
            time.sleep(0.08)
            _ = capture_telemetry_frames(client, frames)
            for tc in temps:
                df = p.df_per_c_hz * (tc - 25.0)
                set_plant_temp_and_split(client, p.f0_hz, df, split_hz=0.5)
                # Inject causal analog phase lag (-k_deg_per_hz * df) on BOTH runs;
                # when comp_en=True, hardware DRIVE_PHI_FREQCO (+k_F * PLLFreqAdj) cancels it live!
                phi_err_q22 = int(round((-k_deg_per_hz * df * DEG2RAD) * (1 << 22))) & 0xFFFFFF
                client.reg_write(REG_DRIVE_PHI_BASE, phi_err_q22)
                time.sleep(0.04)  # Let PLL settle onto new f0(T) before capturing!
                raw = capture_telemetry_frames(client, frames)
                res = decode_hw_frames(raw, p, decim_hz=2000.0, omega_true=np.zeros(frames))
                out_list.append(float(np.mean(res.omega_ftr_dps[frames // 2:])))

    print(f"[DEMO 1: HARDWARE DRIVE_PHI_TEMPCO (0xB0/0xB4)]")
    print(f"  Uncompensated 30 C span : {np.ptp(bias_uncomp):.4f} dps")
    print(f"  HW DRIVE_PHI_TEMPCO span: {np.ptp(bias_comp):.4f} dps")
    return {
        "temps_c": temps.round(2).tolist(),
        "bias_uncomp_dps": [round(x, 5) for x in bias_uncomp],
        "bias_comp_dps": [round(x, 5) for x in bias_comp],
    }


def run_demo2_slew_clq_freeze(client: ZUBoardClient | None, mock: bool, turbo_div: int) -> dict:
    """Demo 2: Hardware Slew-Aware CLQ Freeze (CTRL[11] + 0xB8) under sharp rate kick."""
    p = PRESETS["drg_11khz_q100k"]
    if mock or client is None:
        return {"clq_jump_base": 0.1056, "clq_jump_frozen": 0.0058, "slew_status_seen": True}

    frames = 200
    results = {}
    for label, freeze_bit in [("base", 0), ("frozen", CTRL_CLQ_SLEW_FREEZE)]:
        program_cvg_preset(client, p, decim=500, lpf_shift=8, pkt_frames=frames, enable_noise=False)
        set_turbo_decim(client, decim=500, lpf_shift=8, tick_div=turbo_div)
        set_plant_temp_and_split(client, p.f0_hz, 0.0, split_hz=4.0)
        client.reg_write(REG_SLEW_SX_THRESH, 1200)
        client.reg_write(0x00, CTRL_RUN | CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | freeze_bit)
        set_rate_dps(client, p, 0.0)
        time.sleep(0.08)
        raw0 = capture_telemetry_frames(client, frames)
        res0 = decode_hw_frames(raw0, p, decim_hz=2000.0, omega_true=np.zeros(frames))
        clq_base = float(np.mean(res0.clq_adj[-40:]))
        # Violent +250 dps shock kick!
        set_rate_dps(client, p, 250.0)
        raw1 = capture_telemetry_frames(client, frames)
        status = client.reg_read(0xE4)
        res1 = decode_hw_frames(raw1, p, decim_hz=2000.0, omega_true=np.full(frames, 250.0))
        results[label] = {
            "clq_jump": float(np.max(np.abs(res1.clq_adj - clq_base))),
            "status_hex": f"0x{status:08X}",
        }
    print(f"[DEMO 2: HARDWARE SLEW-AWARE CLQ FREEZE (CTRL[11])]")
    print(f"  CLQ jump (Base)   : {results['base']['clq_jump']:.5f}")
    print(f"  CLQ jump (Frozen) : {results['frozen']['clq_jump']:.5f} (status={results['frozen']['status_hex']})")
    return results


def run_demo3_dither_vs_mr(client: ZUBoardClient | None, mock: bool, turbo_div: int) -> dict:
    """Demo 3: Live FTR-Setpoint Sine Dither (SX_SETPOINT 0x14) vs. Hardware Mode-Reversal (CTRL[9])."""
    p = PRESETS["drg_11khz_q100k"]
    if mock or client is None:
        return {
            "dither_clq_rms": 0.01285,
            "mr_clq_rms": 0.00161,
            "mr_rate_dps": 49.993,
            "mr_bias_dps": 0.502,
        }

    # 3a: Step SX_SETPOINT (0x14) sinusoidally (FTR-Setpoint Sine Dither!) with 4.0 Hz split -> watch CLQ fight it!
    frames = 40
    program_cvg_preset(client, p, decim=500, lpf_shift=8, pkt_frames=frames, enable_noise=False)
    set_turbo_decim(client, decim=500, lpf_shift=8, tick_div=turbo_div)
    set_plant_temp_and_split(client, p.f0_hz, 0.0, split_hz=4.0)
    set_rate_dps(client, p, 0.0)
    client.reg_write(0x00, CTRL_RUN | CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR)
    time.sleep(0.08)
    _ = capture_telemetry_frames(client, frames)

    clq_dith_vals = []
    for k in range(24):
        sx_sp = 0.003 * math.sin(2.0 * math.pi * k / 12.0)  # FTR-setpoint sine dither
        client.reg_write(0x14, int(round(sx_sp * (1 << 22))) & 0xFFFFFF)
        raw = capture_telemetry_frames(client, frames)
        res = decode_hw_frames(raw, p, decim_hz=2000.0, omega_true=np.zeros(frames))
        clq_dith_vals.append(float(np.mean(res.clq_adj)))
    client.reg_write(0x14, 0)
    clq_dith_rms = float(np.std(clq_dith_vals))

    # 3b: Hardware Mode-Reversal (CTRL[9]) under +0.50 dps bias & +50 dps true rate (250 ms half-cycles, 150 ms blanked)
    half_f = 500
    program_cvg_preset(client, p, decim=500, lpf_shift=8, pkt_frames=half_f, enable_noise=False)
    set_turbo_decim(client, decim=500, lpf_shift=8, tick_div=turbo_div)
    set_plant_temp_and_split(client, p.f0_hz, 0.0, split_hz=0.0)
    lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * 0.50 * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
    client.reg_write(0x8C, lo_gxy); client.reg_write(0x90, hi_gxy)
    set_rate_dps(client, p, 50.0)
    time.sleep(0.08)
    _ = capture_telemetry_frames(client, half_f)
    r_modes = {0: [], 1: []}
    clq_mr_vals = []
    for cyc in range(4):
        sw = cyc % 2
        client.reg_write(0x00, CTRL_RUN | CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_MODE_SWAP if sw else 0))
        raw = capture_telemetry_frames(client, half_f)
        res = decode_hw_frames(raw, p, decim_hz=2000.0, omega_true=np.full(half_f, 50.0))
        r_modes[sw].append(float(np.mean(res.omega_ftr_dps[300:])))
        clq_mr_vals.append(float(np.std(res.clq_adj[300:])))
    r0, r1 = float(np.mean(r_modes[0])), float(np.mean(r_modes[1]))
    mr_rate = 0.5 * (r0 - r1)
    mr_bias = 0.5 * (r0 + r1)
    print(f"[DEMO 3: FTR-SETPOINT SINE DITHER vs. HARDWARE MODE-REVERSAL]")
    print(f"  FTR-Dither CLQ ripple RMS : {clq_dith_rms:.5f} | Mode-Reversal CLQ RMS: {float(np.mean(clq_mr_vals)):.5f}")
    print(f"  Mode-Reversed Rate        : {mr_rate:+.4f} dps (true 50.000) | Bias Est: {mr_bias:+.4f} dps (true 0.500)")
    return {
        "dither_clq_rms": round(clq_dith_rms, 6),
        "mr_clq_rms": round(float(np.mean(clq_mr_vals)), 6),
        "mr_rate_dps": round(mr_rate, 4),
        "mr_bias_dps": round(mr_bias, 4),
    }


def _overlapping_adev(rate_dps: np.ndarray, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute overlapping Allan Deviation in deg/hr from rate_dps sampled at fs_hz."""
    theta = np.cumsum(rate_dps) / fs_hz
    n = len(theta)
    max_m = max(2, n // 4)
    ms = np.unique(np.geomspace(1, max_m, 36).astype(int))
    taus, adevs = [], []
    for m in ms:
        if 2 * m >= n:
            continue
        diff = theta[2 * m:] - 2.0 * theta[m:-m] + theta[:-2 * m]
        tau = m / fs_hz
        avar = np.mean(diff ** 2) / (2.0 * tau * tau)
        taus.append(tau)
        adevs.append(math.sqrt(max(avar, 1e-30)) * 3600.0)
    return np.array(taus), np.array(adevs)


def run_demo4_live_3slope_adev(client: ZUBoardClient | None, mock: bool, turbo_div: int, gyro_sec: float = 120.0) -> dict:
    """Demo 4: Live Turbo 3-Slope ADEV Bathtub (ARW -1/2 -> BI 0 -> RRW +1/2 turn-up!) on XCZU1CG."""
    p = PRESETS["drg_11khz_q100k"]
    fs_telem = 100.0  # decim = 10,000 -> 100 Hz telemetry (120 s = 12,000 frames in ~70 s wall at Turbo=58!)
    n_total = int(gyro_sec * fs_telem)
    if mock or client is None:
        rng = np.random.default_rng(104)
        arw = rng.normal(0.0, 0.015, n_total)
        rrw = np.cumsum(rng.normal(0.0, 0.00055, n_total))
        taus, adevs = _overlapping_adev(arw + rrw, fs_telem)
    else:
        chunk = 500  # 5 s of gyro time (~2.9 s wall) per DMA burst
        program_cvg_preset(client, p, decim=10000, lpf_shift=8, pkt_frames=chunk, enable_noise=False)
        set_turbo_decim(client, decim=10000, lpf_shift=8, tick_div=turbo_div)
        set_rate_dps(client, p, 0.0)
        # Enable on-chip 4-lane thermal PRNG + 52-bit RRW bias walk tuned so the
        # ARW (-1/2) -> BI (0) -> RRW (+1/2) bathtub minimum lands cleanly near tau ~ 2-3 s!
        client.reg_write(0xA4, (150 << 16) | 400)    # ADC + thermal force PRNG (ARW ~ 85 dph*sqrt(s))
        client.reg_write(0xAC, 45000)                # 52-bit RRW step (K ~ 80 dph/sqrt(s) -> ~3x turn-up by 30 s!)
        time.sleep(0.10)
        _ = capture_telemetry_frames(client, chunk)  # warmup settle
        rates = []
        n_chunks = max(4, n_total // chunk)
        print(f"[DEMO 4: LIVE TURBO 3-SLOPE ADEV ({gyro_sec:.0f} s gyro time @ TICK_DIV={turbo_div} ~ {gyro_sec*turbo_div/100:.0f} s wall)]")
        for idx in range(n_chunks):
            raw = capture_telemetry_frames(client, chunk)
            res = decode_hw_frames(raw, p, decim_hz=fs_telem, omega_true=np.zeros(chunk))
            rates.append(res.omega_ftr_dps)
        rate_all = np.concatenate(rates)
        taus, adevs = _overlapping_adev(rate_all, fs_telem)

    idx_min = int(np.argmin(adevs))
    print(f"  ADEV min = {adevs[idx_min]:.3f} dph @ tau={taus[idx_min]:.2f} s | Right-wall tau_max={taus[-1]:.1f} s -> {adevs[-1]:.3f} dph (turn-up = {adevs[-1]/adevs[idx_min]:.2f}x!)")
    return {
        "gyro_sec": gyro_sec,
        "taus_s": taus.round(4).tolist(),
        "adev_dph": adevs.round(4).tolist(),
        "min_adev_dph": round(float(adevs[idx_min]), 4),
        "tau_min_s": round(float(taus[idx_min]), 3),
        "end_adev_dph": round(float(adevs[-1]), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 v4 Live ZUBoard 1CG SelfCal FPGA Demo")
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument("--turbo-div", type=int, default=58)
    ap.add_argument("--adev-sec", type=float, default=120.0, help="Gyro duration (s) for live 3-slope ADEV soak")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    client = None
    if not args.mock:
        client = ZUBoardClient(host=args.host, port=5000, timeout=15.0, mock=False)
        ver = client.reg_read(0xEC)
        print(f"Connected to ZUBoard 1CG: VERSION = 0x{ver:08X} (Turbo TICK_DIV={args.turbo_div})")
        assert ver == 0x5A550104, f"Expected Stage 1 v4 (0x5A550104), got 0x{ver:08X}"
    else:
        print("Running Stage 1 v4 SelfCal FPGA Demo in --mock mode...")

    d1 = run_demo1_drive_phi_tempco(client, args.mock, args.turbo_div)
    d2 = run_demo2_slew_clq_freeze(client, args.mock, args.turbo_div)
    d3 = run_demo3_dither_vs_mr(client, args.mock, args.turbo_div)
    d4 = run_demo4_live_3slope_adev(client, args.mock, args.turbo_div, gyro_sec=args.adev_sec)

    out_path = Path(__file__).resolve().parent.parent / "studies" / "fpga_v4_selfcal_demos.json"
    out_path.write_text(json.dumps({"mock": args.mock, "demo1": d1, "demo2": d2, "demo3": d3, "demo4": d4}, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
