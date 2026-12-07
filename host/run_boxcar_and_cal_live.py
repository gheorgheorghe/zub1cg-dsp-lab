#!/usr/bin/env python3
"""Live ZUBoard 1CG verification of:
  1. Hardware REG_DECIM[23:20] zero-DSP pre-decimation boxcar (100 Hz boxcar_log2=13,
     N=8192) ADEV parity vs. 100 Hz point-sampled (boxcar=0) and 1000 Hz reference.
  2. Live calibrated scale-factor linearity (-500 -> +500 dps, HW_SF_CAL_DEFAULT).
  3. Live 10-80 Hz 3-axis coning (OLD FF vs. CALIBRATED LPF-matched FF + Bortz)
     using a zero-gap single-burst DDR4 DMA stream (2,500 frames <= 2,730 max).
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from host.gyro_dashboard import decode_hw_frames
from host.run_coning_vre_tests import integrate_strapdown_method
from host.run_nav_grade_qualification import (
    connect_triad,
    oadev_dph,
    program_and_stream_triad,
)
from model.mems_gyro_model import DEG2RAD, PRESETS, RAD2DEG

OUT_PATH = Path(__file__).resolve().parents[1] / "studies" / "hil_datasets" / "stage1_boxcar_and_cal_live.json"


def install_udp_retries(c) -> None:
    """Wrap reg_read, reg_write, and dma_tx_load with fast UDP drop recovery."""
    orig_read = c.reg_read
    orig_write = c.reg_write
    orig_tx = c.dma_tx_load

    def _drain() -> None:
        if c.sock is None:
            return
        old_t = c.sock.gettimeout()
        c.sock.settimeout(0.02)
        try:
            while True:
                c.sock.recvfrom(2048)
        except (socket.timeout, TimeoutError):
            pass
        finally:
            c.sock.settimeout(old_t)

    def _with_retry(fn, *args, reg_timeout: float | None = None, **kwargs):
        last_exc = None
        for attempt in range(5):
            old_t = c.sock.gettimeout() if c.sock is not None else None
            try:
                if reg_timeout is not None and c.sock is not None:
                    c.sock.settimeout(reg_timeout)
                return fn(*args, **kwargs)
            except (socket.timeout, TimeoutError) as exc:
                last_exc = exc
                print(f"    [udp retry {attempt + 1}/5 after timeout in {fn.__name__}]")
                _drain()
                time.sleep(0.05)
            finally:
                if reg_timeout is not None and c.sock is not None and old_t is not None:
                    c.sock.settimeout(old_t)
        raise last_exc  # type: ignore[misc]

    c.reg_read = lambda *a, **kw: _with_retry(orig_read, *a, reg_timeout=1.5, **kw)
    c.reg_write = lambda *a, **kw: _with_retry(orig_write, *a, reg_timeout=1.5, **kw)
    c.dma_tx_load = lambda *a, **kw: _with_retry(orig_tx, *a, reg_timeout=2.0, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coning-only", action="store_true", help="Re-run Test 3 only and merge into existing JSON")
    args = ap.parse_args()

    c = None
    for attempt in range(6):
        try:
            c = connect_triad("192.168.1.10")
            break
        except Exception as exc:
            print(f"Waiting for ZUBoard lwIP ({attempt + 1}/6): {exc}")
            time.sleep(2.0)
    assert c is not None, "Could not connect to ZUBoard 1CG @ 192.168.1.10:5000"
    install_udp_retries(c)
    print("CONNECTED TO LIVE 200 MHz STAGE 1 v4 + BOXCAR SILICON (VER=0x5A550104, 3-Axis Triad)")
    p = PRESETS["drg_11khz_q100k"]

    existing = json.loads(OUT_PATH.read_text()) if (args.coning_only and OUT_PATH.is_file()) else {}

    if not args.coning_only:
        # ------------------------------------------------------------------
        # 1. Live 100 Hz Hardware Boxcar (N=8192) vs 100 Hz Raw vs 1 kHz Ref
        # ------------------------------------------------------------------
        print("\n=== TEST 1: LIVE SILICON 100 Hz BOXCAR (N=8192) vs 100 Hz RAW vs 1 kHz ADEV PARITY ===")
        taus_all = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 100.0]
        boxcar_results = {}

        for key, fs_hw, b_log2, dur_s, label in [
            ("100hz_raw",   100.0,  0, 300.0, "100 Hz Point-Sampled (boxcar=0)"),
            ("100hz_box13", 100.0, 13, 300.0, "100 Hz Hardware Boxcar (N=8192, 10x less UDP)"),
            ("1000hz_ref", 1000.0,  0, 300.0, "1 kHz Reference (boxcar=0)"),
        ]:
            n = int(round(dur_s * fs_hw))
            w_cmd = np.zeros((n, 3), dtype=np.float64)
            rx, _, wall_s = program_and_stream_triad(
                c, w_cmd, fs_hw, notch_2f0=True, slew_freeze=True, boxcar_log2=b_log2, seed_offset=42, chunk=128
            )
            w_ftr = np.zeros((n, 3), dtype=np.float64)
            dy_m = np.zeros(3)
            for ax in range(3):
                res = decode_hw_frames(rx[:, ax, :], p, decim_hz=fs_hw, omega_true=w_cmd[:, ax])
                w_ftr[:, ax] = res.omega_ftr_dps
                dy_m[ax] = float(res.dy.mean())
            taus_use = [t for t in taus_all if t <= dur_s / 3.0 + 1e-9]
            adev_ax = [oadev_dph(w_ftr[:, ax], fs_hw, taus_use) for ax in range(3)]
            adev_rms = [round(math.sqrt(sum(adev_ax[a][j] ** 2 for a in range(3)) / 3.0), 4) for j in range(len(taus_use))]
            means_dph = [round(float(w_ftr[:, a].mean() * 3600.0), 3) for a in range(3)]
            udp_mb = round((n * 24 * 4) / 1e6, 3)
            pick = {t: adev_rms[taus_use.index(t)] for t in [1.0, 10.0, 30.0, 100.0] if t in taus_use}
            print(
                f"  [{label:46s}] {dur_s:4.0f}s in {wall_s:5.1f}s | UDP={udp_mb:5.2f} MB | "
                f"OADEV={pick} | bias={means_dph}"
            )
            boxcar_results[key] = {
                "label": label,
                "fs_hw_hz": fs_hw,
                "boxcar_log2": b_log2,
                "boxcar_n": (1 << b_log2) if b_log2 > 0 else 1,
                "dur_s": dur_s,
                "wall_s": round(wall_s, 2),
                "n_frames": n,
                "udp_mb": udp_mb,
                "taus_s": taus_use,
                "adev_rms_dph": adev_rms,
                "mean_bias_dph": means_dph,
                "mean_dy": [float(f"{v:.3e}") for v in dy_m],
            }

        # ------------------------------------------------------------------
        # 2. Live Silicon Calibrated Scale-Factor Linearity (-500..+500 dps)
        # ------------------------------------------------------------------
        print("\n=== TEST 2: LIVE SILICON CALIBRATED SCALE FACTOR (-500 -> +500 dps) ===")
        sf_rates = [-500.0, -250.0, -100.0, -20.0, 0.0, 20.0, 100.0, 250.0, 500.0]
        y_old, y_cal = [], []
        for i, rate in enumerate(sf_rates):
            n_sf = 1200
            w_cmd = np.zeros((n_sf, 3), dtype=np.float64)
            w_cmd[:, 0] = rate
            rx, _, _ = program_and_stream_triad(
                c, w_cmd, 1000.0, notch_2f0=True, slew_freeze=True, seed_offset=300 + i, warm_s=0.12, chunk=n_sf
            )
            ro = decode_hw_frames(rx[:, 0, :], p, 1000.0, w_cmd[:, 0], sf_cal=1.0, match_lpf_ff=False)
            rn = decode_hw_frames(rx[:, 0, :], p, 1000.0, w_cmd[:, 0])
            y_old.append(float(ro.omega_ftr_dps[400:].mean()))
            y_cal.append(float(rn.omega_ftr_dps[400:].mean()))
        x_in = np.array(sf_rates)
        sl_old = float(np.polyfit(x_in, y_old, 1)[0])
        sl_cal, ic_cal = np.polyfit(x_in, y_cal, 1)
        nl_ppm = float(np.max(np.abs((np.array(y_cal) - (sl_cal * x_in + ic_cal)) / 500.0 * 1e6)))
        print(
            f"  [LIVE SF +-500 dps] OLD slope err={(sl_old - 1.0) * 1e6:+.2f} ppm -> "
            f"CALIBRATED={(sl_cal - 1.0) * 1e6:+.2f} ppm | max NL={nl_ppm:.2f} ppm FS"
        )
        sf_live = {
            "rates_dps": sf_rates,
            "old_meas_dps": [round(v, 6) for v in y_old],
            "cal_meas_dps": [round(v, 6) for v in y_cal],
            "old_slope_err_ppm": round((sl_old - 1.0) * 1e6, 2),
            "cal_slope_err_ppm": round((sl_cal - 1.0) * 1e6, 2),
            "max_nl_ppm_fs": round(nl_ppm, 2),
        }
    else:
        boxcar_results = existing["boxcar_parity"]
        sf_live = existing["sf_live"]

    # ------------------------------------------------------------------
    # 3. Live Silicon 10-80 Hz Coning: Zero-Gap Single-Burst DDR4 DMA
    #    (2,500 Triad frames <= 2,730 MAX_CAPTURE_SAMPLES/24 -> 0 chunk gaps!)
    # ------------------------------------------------------------------
    print("\n=== TEST 3: LIVE SILICON 10-80 Hz ZERO-GAP CONING (OLD FF vs CALIBRATED FF) ===")
    coning_cases = [(10.0, 15.0), (20.0, 22.0), (30.0, 28.0), (40.0, 35.0), (60.0, 45.0), (80.0, 55.0)]
    coning_rows = []
    fs_hw = 1000.0
    for idx, (fc, amp) in enumerate(coning_cases):
        dur, settle = 2.0, 0.5
        n_tot = int(round((dur + settle) * fs_hw))
        t = np.arange(n_tot, dtype=np.float64) / fs_hw
        wc = 2.0 * math.pi * fc
        w_cmd = np.zeros((n_tot, 3), dtype=np.float64)
        w_cmd[:, 0] = amp * np.sin(wc * t)
        w_cmd[:, 1] = amp * np.cos(wc * t)
        rx, _, _ = program_and_stream_triad(
            c, w_cmd, fs_hw, notch_2f0=True, slew_freeze=True, seed_offset=600 + idx, chunk=n_tot
        )
        k0 = int(round(settle * fs_hw))

        w_old = np.zeros((n_tot - k0, 3))
        w_cal = np.zeros((n_tot - k0, 3))
        for ax in range(3):
            ro = decode_hw_frames(rx[:, ax, :], p, fs_hw, w_cmd[:, ax], sf_cal=1.0, match_lpf_ff=False)
            rn = decode_hw_frames(rx[:, ax, :], p, fs_hw, w_cmd[:, ax])
            w_old[:, ax] = ro.omega_ff_dps[k0:] * DEG2RAD
            w_cal[:, ax] = rn.omega_ff_dps[k0:] * DEG2RAD

        sub_t = np.arange((n_tot - k0) * 10) / (fs_hw * 10.0)
        w_fine = np.zeros((len(sub_t), 3))
        w_fine[:, 0] = amp * DEG2RAD * np.sin(wc * (sub_t + t[k0]))
        w_fine[:, 1] = amp * DEG2RAD * np.cos(wc * (sub_t + t[k0]))
        sinc_zoh = math.sin(math.pi * fc / fs_hw) / (math.pi * fc / fs_hw)
        R_ref = integrate_strapdown_method(w_fine, fs_hw * 10.0, 100, "bortz")
        R_tr1k = integrate_strapdown_method(w_cmd[k0:] * DEG2RAD, fs_hw, 10, "bortz")
        R_old = integrate_strapdown_method(w_old, fs_hw, 10, "bortz")
        R_cal = integrate_strapdown_method(w_cal, fs_hw, 10, "bortz")
        R_cal_zoh = integrate_strapdown_method(w_cal / sinc_zoh, fs_hw, 10, "bortz")

        d_old = Rotation.from_matrix(R_ref[-1].T @ R_old[-1]).as_rotvec()[2] * RAD2DEG * 3600.0 / dur
        d_cal = Rotation.from_matrix(R_ref[-1].T @ R_cal[-1]).as_rotvec()[2] * RAD2DEG * 3600.0 / dur
        d_cal_zoh = Rotation.from_matrix(R_ref[-1].T @ R_cal_zoh[-1]).as_rotvec()[2] * RAD2DEG * 3600.0 / dur
        d_tr1k = Rotation.from_matrix(R_ref[-1].T @ R_tr1k[-1]).as_rotvec()[2] * RAD2DEG * 3600.0 / dur

        te = np.arange(n_tot - k0) / fs_hw
        s_ref, c_ref = np.sin(wc * (te + t[k0])), np.cos(wc * (te + t[k0]))
        g_old = math.hypot(2 * np.mean((w_old[:, 0] * RAD2DEG) * s_ref), 2 * np.mean((w_old[:, 0] * RAD2DEG) * c_ref)) / amp
        g_cal = math.hypot(2 * np.mean((w_cal[:, 0] * RAD2DEG) * s_ref), 2 * np.mean((w_cal[:, 0] * RAD2DEG) * c_ref)) / amp
        zoh_db = 20.0 * math.log10(sinc_zoh)
        print(
            f"  [ZERO-GAP {fc:4.0f} Hz] gain: {20 * math.log10(g_old):+.3f} -> {20 * math.log10(g_cal):+.3f} dB "
            f"(ZOH-corr={20 * math.log10(g_cal) - zoh_db:+.3f} dB) | "
            f"Bortz: OLD={d_old:+7.2f} -> CAL={d_cal:+6.2f} (ZOH-corr={d_cal_zoh:+5.2f}, net={d_cal_zoh - d_tr1k:+5.2f}) dph"
        )
        coning_rows.append({
            "freq_hz": fc,
            "amp_dps": amp,
            "old_gain_db": round(20 * math.log10(g_old), 3),
            "cal_gain_db": round(20 * math.log10(g_cal), 3),
            "zoh_corr_gain_db": round(20 * math.log10(g_cal) - zoh_db, 3),
            "mm2s_zoh_db": round(zoh_db, 3),
            "old_bortz_dph": round(d_old, 3),
            "cal_bortz_dph": round(d_cal, 3),
            "cal_bortz_zoh_corr_dph": round(d_cal_zoh, 3),
            "truth_1khz_floor_dph": round(d_tr1k, 3),
            "net_sensor_bortz_dph": round(d_cal_zoh - d_tr1k, 3),
        })

    out = {
        "fpga_version": "0x5A550104",
        "vivado_signoff": {
            "pl_clk_mhz": 200,
            "wns_ns": 0.124,
            "whs_ns": 0.010,
            "clb_luts": 28991,
            "clb_regs": 22358,
            "dsp48e2": 174,
            "bram_tiles": 4.5,
        },
        "boxcar_parity": boxcar_results,
        "sf_live": sf_live,
        "coning_live": coning_rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED ALL LIVE SILICON RESULTS -> {OUT_PATH}")


if __name__ == "__main__":
    main()
