#!/usr/bin/env python3
"""Comprehensive Tier 3 (270 MHz, II=14 + R5F Single-Nav 32-Cmd Batch) Live ZUBoard 1CG Silicon Benchmark."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "host") not in sys.path:
    sys.path.insert(0, str(REPO / "host"))

from host.generate_hil_imu_csvs import TIERS, run_triad_on_fpga
from host.gnc_closed_loop import (
    BOOSTER_BLACKOUT_END_NOM_S,
    BOOSTER_BLACKOUT_START_S,
    BOOSTER_RADALT_LOCK_M,
    build_booster_rtls_aero_truth,
)
from host.gyro_dashboard import (
    SMALL_COEFF_FRAC,
    _to_s24,
    _to_s36,
    detect_ftrt_tier,
    notch_taps_for_fs,
    pack_rrw_notch_reg,
)
from host.imu_client import (
    IMU_CMD_FLAG_BARO_VALID,
    IMU_CMD_FLAG_GNSS_VALID,
    IMU_CMD_FLAG_RESET,
    IMU_NAV_FLAG_FLEX_NOTCH_EN,
    IMU_NAV_FLAG_GNC_EXT_NAV,
    IMU_NAV_FLAG_GNC_FC_EN,
    IMU_NAV_FLAG_GNC_SINGLE_F32,
    ImuNavCmd,
)
from host.run_lunar_gnc_mc_silicon import capture_live_silicon_gyro_residuals, verify_pl_int8_tcn_silicon
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import DEG2RAD, PRESETS, allan_deviation

OUT_PATH = Path(__file__).resolve().parent / "tier3_full_silicon_bench.json"


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _pause_cockpit(port: int) -> None:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/config",
            data=b'{"paused": true}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.5) as r:
            _ = r.read()
    except Exception:
        pass


def main() -> None:
    _pause_cockpit(8990)
    _pause_cockpit(8991)

    receipt: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hw": {},
        "triad_sweep": [],
        "linearity_125k": {},
        "waveforms_step": {},
        "dynamic_notch_250k": {},
        "adev_parity": {},
        "pl_tcn": {},
        "mc_20shot": [],
        "r5f_ipc": {},
        "cockpit_ftrt": [],
    }

    with ZUBoardClient("192.168.1.10", 5000, timeout=10.0) as client:
        ver = int(client.reg_read(0xEC))
        st = int(client.reg_read(0xE4))
        tcn_st = int(client.reg_read(0xF4))
        tier_nib, ii_min, pl_clk_hz = detect_ftrt_tier(client)
        receipt["hw"] = {
            "version_hex": f"0x{ver:08X}",
            "status_hex": f"0x{st:08X}",
            "tcn_status_hex": f"0x{tcn_st:08X}",
            "tier_detected": tier_nib,
            "pl_clk_mhz": round(pl_clk_hz / 1e6, 3),
            "ii_min": ii_min,
            "axis_tick_mhz": round((pl_clk_hz / ii_min) / 1e6, 3),
        }
        print(
            f"LIVE ZUBoard 1CG: VER=0x{ver:08X} STATUS=0x{st:08X} "
            f"TCN_ST=0x{tcn_st:08X} Tier={tier_nib} ({pl_clk_hz/1e6:.1f} MHz, II={ii_min} -> {pl_clk_hz/ii_min/1e6:.2f} MHz/axis)"
        )

        # 1. Verify on-chip PL INT8 TCN 0-LSB parity (70 steps)
        tcn_res = verify_pl_int8_tcn_silicon(client)
        receipt["pl_tcn"] = {
            "max_lsb_diff": tcn_res.get("max_lsb_diff"),
            "cancellation_pct": tcn_res.get("cancellation_pct"),
            "ctrl15_gating_ok": tcn_res.get("ctrl15_gating_ok"),
            "status_hex": tcn_res.get("status_hex"),
        }
        print(
            f"PL INT8 TCN: max_diff={tcn_res['max_lsb_diff']} LSB | "
            f"cancel={tcn_res['cancellation_pct']}% | gating={tcn_res['ctrl15_gating_ok']}"
        )

        # 2a. 20.0 s 3-axis Triad step sweep (1000 / 500 / 250 / 200 / 125 kHz, Noise OFF)
        print(f"\n=== Workflow 2a: Tier {tier_nib} 3-Axis Triad Sweep (20.0 s @ 100 Hz, II={ii_min}, {pl_clk_hz/1e6:.0f} MHz) ===")
        tier_nonoise = dict(TIERS["stage1_v4_selfcal"])
        tier_nonoise.update({"adc_noise": 0, "force_noise": 0, "rrw_step": 0, "bias_dph": [0.0, 0.0, 0.0]})
        N = 2000
        t_step = np.arange(N, dtype=np.float64) * 0.01
        w_true = np.zeros((N, 3), dtype=np.float64)
        w_true[1000:, 0] = 100.0
        w_true[1000:, 1] = -50.0
        w_true[1000:, 2] = 25.0
        f_norm = np.ones(N, dtype=np.float64)

        for fs_hil in [1_000_000.0, 500_000.0, 250_000.0, 200_000.0, 125_000.0]:
            t0 = time.perf_counter()
            w_out, _, _, meta = run_triad_on_fpga(
                client,
                tier_nonoise,
                w_true,
                f_norm,
                fs_out_hz=100.0,
                turbo_div=32,  # auto-upgrades to 14 on Tier 3
                fs_hw_min=100.0,
                boxcar_log2=14,
                fs_hil_hz=fs_hil,
            )
            wall = time.perf_counter() - t0
            ss_x = float(np.mean(w_out[1200:, 0]))
            ss_y = float(np.mean(w_out[1200:, 1]))
            ss_z = float(np.mean(w_out[1200:, 2]))
            err_x = (ss_x - 100.0) / 100.0 * 1e6
            err_y = (ss_y - (-50.0)) / (-50.0) * 1e6
            err_z = (ss_z - 25.0) / 25.0 * 1e6
            max_3ax_ppm = max(abs(err_x), abs(err_y), abs(err_z))
            zero_rms_dph = float(np.std(w_out[200:950, 0]) * 3600.0)
            row = {
                "fs_hil_hz": fs_hil,
                "wall_s": round(wall, 3),
                "ftrt_x": round(20.0 / wall, 2),
                "steady_ftrt_x": round((pl_clk_hz / ii_min) / fs_hil, 2),
                "err_x_ppm": round(err_x, 1),
                "err_y_ppm": round(err_y, 1),
                "err_z_ppm": round(err_z, 1),
                "max_3ax_ppm": round(max_3ax_ppm, 1),
                "zero_rms_dph": round(zero_rms_dph, 3),
                "boxcar_log2": meta.get("boxcar_log2"),
            }
            receipt["triad_sweep"].append(row)
            print(
                f"  fs_hil={fs_hil/1e3:5.0f} kHz | wall={wall:.3f}s ({20.0/wall:6.2f}x RT, "
                f"ceil={row['steady_ftrt_x']:6.2f}x) | SF err=[{err_x:+6.1f}, {err_y:+6.1f}, {err_z:+6.1f}] ppm "
                f"(max={max_3ax_ppm:.1f}) | zero_rms={zero_rms_dph:.3f} dph"
            )
            if fs_hil in (1_000_000.0, 250_000.0, 125_000.0):
                key = f"{int(fs_hil // 1000)}k"
                receipt["waveforms_step"][key] = {
                    "t_full": np.round(t_step[::5], 3).tolist(),
                    "x_full": np.round(w_out[::5, 0], 5).tolist(),
                    "y_full": np.round(w_out[::5, 1], 5).tolist(),
                    "z_full": np.round(w_out[::5, 2], 5).tolist(),
                    "t_zoom": np.round(t_step[950:1150], 3).tolist(),
                    "x_zoom": np.round(w_out[950:1150, 0], 5).tolist(),
                    "x_true_zoom": w_true[950:1150, 0].tolist(),
                }

        # 2b. +-400 dps linearity sweep @ 125 kHz
        w_lin = np.zeros((1200, 3), dtype=np.float64)
        rates_lin = [-400.0, -200.0, -50.0, 50.0, 200.0, 400.0]
        for idx_r, rv in enumerate(rates_lin):
            w_lin[idx_r * 200 : (idx_r + 1) * 200, :] = rv
        w_lin_out, _, _, _ = run_triad_on_fpga(
            client, tier_nonoise, w_lin, np.ones(1200), fs_out_hz=100.0,
            turbo_div=32, fs_hw_min=100.0, boxcar_log2=14, fs_hil_hz=125_000.0,
        )
        lin_ppms = []
        for idx_r, rv in enumerate(rates_lin):
            seg = w_lin_out[idx_r * 200 + 80 : (idx_r + 1) * 200 - 10, :]
            ppms = [round(float((np.mean(seg[:, a]) - rv) / rv * 1e6), 1) for a in range(3)]
            lin_ppms.append({"rate_dps": rv, "err_ppm": ppms})
        receipt["linearity_125k"] = {"points": lin_ppms}
        print(f"  125 kHz +-400 dps linearity: {lin_ppms}")

        # 2c. Live silicon unaliased 62.5 kHz capture of dynamic SRLC32E 2*f0 notch @ 250 kHz (with FIFO flush!)
        print("\n=== Workflow 2c: Live Silicon Dynamic SRLC32E 2*f0 Notch @ 250 kHz ===")
        p = PRESETS["drg_11khz_q100k"]
        fs_n = 250_000.0
        dt_n = 1.0 / fs_n
        w0 = p.w0
        k_xy = 2.0 * p.angular_gain * (20.0 * DEG2RAD)
        pll_scale = (2**40 / (2.0 * math.pi * fs_n)) / (2**22)
        d1, d2 = notch_taps_for_fs(fs_n, p.f0_hz)
        rrw_notch = pack_rrw_notch_reg(0, fs_n, p.f0_hz, tier2=True)
        vx_q44 = int(round(0.95 * (1 << 44)))
        pairs = [
            (0x00, (3 << 13) | 0x20),
            (0x04, ((ii_min & 0xFF) << 24) | (6 << 16) | 4),  # decim=4 -> 62.5 kHz unaliased capture, boxcar=0
            (0x08, 128),
            (0x0C, int(round((p.f0_hz / fs_n) * (2**32))) & 0xFFFFFFFF),
            (0x10, 1 << 22), (0x14, 0), (0x18, 0),
            (0x1C, _to_s24(800.0 * pll_scale, 14)),
            (0x20, _to_s24(200_000.0 * dt_n * pll_scale, 14)),
            (0x24, _to_s24(160.0, 14)),
            (0x28, _to_s24(5_000.0 * dt_n, 14)),
            (0x2C, _to_s24(240.0, 14)),
            (0x30, _to_s24(12_000.0 * dt_n, 14)),
            (0x34, _to_s24(240.0, 14)),
            (0x38, _to_s24(12_000.0 * dt_n, 14)),
            (0xA4, 0), (0xA8, 0xA5A51337), (0xAC, rrw_notch),
            (0xB0, 0), (0xB4, 0), (0xB8, 0), (0xBC, 0),
            (0x44, 0), (0x48, 0),
            (0x4C, vx_q44 & 0xFFFFFFFF), (0x50, (vx_q44 >> 32) & 0xFFFF),
            (0x3C, 0), (0x40, int(round((w0 / p.q_x) * (1 << 22))) & 0xFFFFFFFF),
        ]
        for addr_lo, val, frac in [
            (0x54, math.cos(w0 * dt_n), 34),
            (0x5C, math.sin(w0 * dt_n), 34),
            (0x64, math.cos(w0 * dt_n), 34),
            (0x6C, math.sin(w0 * dt_n), 34),
            (0x74, 0.5 * (w0 / p.q_x) * dt_n, SMALL_COEFF_FRAC),
            (0x7C, 0.5 * (w0 / p.q_y) * dt_n, SMALL_COEFF_FRAC),
            (0x84, 0.5 * k_xy * dt_n, SMALL_COEFF_FRAC),
            (0x8C, 0.0, SMALL_COEFF_FRAC),
            (0x94, 0.0, SMALL_COEFF_FRAC),
            (0x9C, 0.5 * dt_n, 36),
        ]:
            lo, hi = _to_s36(val, frac)
            pairs.append((addr_lo, lo))
            pairs.append((addr_lo + 4, hi))
        pairs.append((0x00, (3 << 13) | 0xDE))
        pairs.append((0x00, (2 << 19) | 0x1F))
        client.reg_batch_write(pairs)
        time.sleep(0.06)
        _ = client.capture_words(128 * 8)  # flush pre-settled S2MM FIFO
        raw_off = client.capture_words(128 * 8).reshape(128, 8)
        client.reg_write(0x00, (2 << 19) | 0x041F)
        time.sleep(0.02)
        _ = client.capture_words(128 * 8)  # flush pre-notch S2MM FIFO transient!
        raw_on = client.capture_words(128 * 8).reshape(128, 8)
        dy_off = raw_off[:, 1].astype(np.float64) / float(1 << 22)
        dy_on = raw_on[:, 1].astype(np.float64) / float(1 << 22)
        ac_off = dy_off - float(np.mean(dy_off))
        ac_on = dy_on - float(np.mean(dy_on))
        rms_off = float(np.sqrt(np.mean(ac_off**2)))
        rms_on = float(np.sqrt(np.mean(ac_on**2)))
        rej_db = 20.0 * math.log10(max(rms_off / max(rms_on, 1e-12), 1.0))
        receipt["dynamic_notch_250k"] = {
            "d1": d1,
            "d2": d2,
            "fs_cap_hz": fs_n / 4.0,
            "dy_rms_off": rms_off,
            "dy_rms_on": rms_on,
            "rejection_db": round(rej_db, 2),
            "dy_off_samples": np.round(ac_off[:64], 7).tolist(),
            "dy_on_samples": np.round(ac_on[:64], 7).tolist(),
        }
        print(f"  SRLC32E Notch @ 250 kHz (d1={d1}, d2={d2}, 62.5 kHz cap): DY AC RMS {rms_off:.3e} -> {rms_on:.3e} ({rej_db:.2f} dB)")

        # 2d. 60.0 s Noise-ON ARW & ADEV Parity (1000 kHz vs 250 kHz vs 125 kHz)
        # Note: allan_deviation() in model/mems_gyro_model.py already returns sigma(tau) in deg/hr!
        print("\n=== Workflow 2d: 60.0 s Live Silicon Zero-Rate ADEV & ARW Parity (1000 / 250 / 125 kHz) ===")
        N_ad = 6000
        w_zero = np.zeros((N_ad, 3), dtype=np.float64)
        f_ones = np.ones(N_ad, dtype=np.float64)
        for fs_hil in [1_000_000.0, 250_000.0, 125_000.0]:
            t0 = time.perf_counter()
            w_ad, _, _, _ = run_triad_on_fpga(
                client,
                TIERS["stage1_v4_selfcal"],
                w_zero,
                f_ones,
                fs_out_hz=100.0,
                turbo_div=32,
                fs_hw_min=100.0,
                boxcar_log2=14,
                fs_hil_hz=fs_hil,
            )
            wall = time.perf_counter() - t0
            taus, ad_x = allan_deviation(w_ad[200:, 0], fs_hz=100.0)
            _, ad_y = allan_deviation(w_ad[200:, 1], fs_hz=100.0)
            _, ad_z = allan_deviation(w_ad[200:, 2], fs_hz=100.0)
            ad_mean_dph = (ad_x + ad_y + ad_z) / 3.0
            adev_1s = round(float(np.interp(1.0, taus, ad_mean_dph)), 3)
            key = f"{int(fs_hil // 1000)}k"
            receipt["adev_parity"][key] = {
                "wall_s": round(wall, 3),
                "ftrt_x": round(60.0 / wall, 2),
                "std_dps": [round(float(np.std(w_ad[200:, a])), 6) for a in range(3)],
                "mean_dph": [round(float(np.mean(w_ad[200:, a]) * 3600.0), 3) for a in range(3)],
                "adev_1s_dph": adev_1s,
                "taus_s": np.round(taus, 4).tolist(),
                "adev_dph": np.round(ad_mean_dph, 4).tolist(),
            }
            print(
                f"  60s ADEV @ {fs_hil/1e3:4.0f} kHz | wall={wall:.3f}s ({60.0/wall:6.2f}x RT) | "
                f"std_dps={receipt['adev_parity'][key]['std_dps']} | ADEV(1s)={adev_1s:.3f} dph"
            )

        # 3. Workflow 3: 20-shot MC single-burst S2MM capture (4,800 frames = 48.0 s)
        print("\n=== Workflow 3: 20-Shot Monte Carlo Single-Burst Capture (4,800 Triad Frames) ===")
        for fs_hil in [1_000_000.0, 250_000.0, 200_000.0, 125_000.0]:
            t0 = time.perf_counter()
            res_mc, meta_mc = capture_live_silicon_gyro_residuals(
                client, "stage1_v4_selfcal", n_runs=20, n_steps=24, fs_hz=10.0, fs_hil_hz=fs_hil
            )
            wall = time.perf_counter() - t0
            row = {
                "fs_hil_hz": fs_hil,
                "wall_s": round(wall, 3),
                "frames": int(meta_mc.get("frames_captured", 4800)),
                "std_dps": round(float(np.std(res_mc)), 6),
                "ftrt_x": round(48.0 / wall, 2),
            }
            receipt["mc_20shot"].append(row)
            print(f"  20-shot MC @ {fs_hil/1e3:4.0f} kHz: wall={wall:.3f}s ({row['ftrt_x']:6.2f}x RT) | std_dps={row['std_dps']}")

        # 4. Workflow 4: True 100 Hz (dt = 0.01 s) Bare-Metal Cortex-R5F Flight Computer & ESKF Replay
        #    4,800 dynamic steps = 48.00 s real flight window from plasma blackout (t=231.08 s, 6,474 m)
        #    through GNSS reacquisition (10 Hz), RadAlt/RadDop lock (20 Hz), and landing burn to touchdown (t=279.07 s).
        print("\n=== Workflow 4: Live 100 Hz Cortex-R5F GNC Flight Computer & ESKF Replay (48.00 s, 4,800 Steps) ===")
        truth = build_booster_rtls_aero_truth(duration_s=280.0, fs_hz=100.0)
        td_idx = int(np.argmax(truth["pos_w"][1000:, 2] <= 0.05)) + 1000
        i1 = td_idx + 1
        n_dyn = 4800
        i0 = i1 - n_dyn
        sim_dur_s = n_dyn * 0.01
        p0 = truth["pos_w"][i0]
        v0 = truth["vel_w"][i0]
        R0 = truth["R_wb"][i0]
        q_xyzw = Rotation.from_matrix(R0).as_quat()
        q_wxyz = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))

        def build_r5f_cmds(n_steps: int, step_base: int, extra_flag: int = 0) -> list[ImuNavCmd]:
            cmds: list[ImuNavCmd] = [
                ImuNavCmd(
                    step_id=step_base,
                    flags=IMU_CMD_FLAG_RESET | IMU_NAV_FLAG_GNC_FC_EN | extra_flag,
                    dt_s=0.01,
                    f_meas_mps2=tuple(float(v) for v in truth["f_b"][i0]),
                    gnss_pos_m=tuple(float(v) for v in p0),
                    init_vel_mps=tuple(float(v) for v in v0),
                    init_quat=q_wxyz,
                    sig_a_nom=0.02,
                    sig_g_nom=0.0002,
                    sig_bg_rw=1e-5,
                    bg0_std=3e-5,
                )
            ]
            for idx_rel in range(n_steps):
                k = i0 + idx_rel
                tk = float(truth["t"][k])
                alt_k = float(truth["pos_w"][k, 2])
                in_bo = BOOSTER_BLACKOUT_START_S <= tk <= BOOSTER_BLACKOUT_END_NOM_S
                fl = IMU_NAV_FLAG_GNC_FC_EN | IMU_NAV_FLAG_FLEX_NOTCH_EN | extra_flag
                if (not in_bo) and (idx_rel % 10 == 0):  # Realistic 10 Hz GNSS fixes
                    fl |= IMU_CMD_FLAG_GNSS_VALID
                rad_due = (alt_k <= BOOSTER_RADALT_LOCK_M) and (idx_rel % 5 == 0)  # Realistic 20 Hz RadAlt/RadDop
                if rad_due:
                    fl |= IMU_CMD_FLAG_BARO_VALID
                cmds.append(
                    ImuNavCmd(
                        step_id=step_base + 1 + idx_rel,
                        flags=fl,
                        dt_s=0.01,
                        w_meas_rads=tuple(float(v) for v in truth["w_b"][k]),
                        f_meas_mps2=tuple(float(v) for v in truth["f_b"][k]),
                        gnss_pos_m=tuple(float(v) for v in truth["pos_w"][k]),
                        alt_baro_m=alt_k,
                        reserved_cmd=(
                            0,
                            _f32_to_u32(float(truth["vel_w"][k, 2])) if rad_due else 0,
                            _f32_to_u32(tk),
                        ),
                    )
                )
            return cmds

        # 4a. Legacy single-step baseline on 150 steps
        n_par = 150
        cmds_leg = build_r5f_cmds(n_par, step_base=1000)
        t_leg0 = time.perf_counter()
        mbs_leg = []
        for cmd in cmds_leg:
            client.write_imu_cmd(cmd)
            mb = client.read_imu_nav(strict=True)
            while mb.last_step_id != cmd.step_id:
                mb = client.read_imu_nav(strict=True)
            mbs_leg.append(mb)
        wall_leg_150 = time.perf_counter() - t_leg0
        ms_per_step_leg = (wall_leg_150 / len(cmds_leg)) * 1000.0
        leg_ftrt_100hz_x = round((1000.0 / max(ms_per_step_leg, 1e-3)) / 100.0, 2)

        # 4b. Dual-nav compact batch (27 cmds/pkt, bit-exact parity vs legacy!)
        cmds_dual = build_r5f_cmds(n_dyn, step_base=10000, extra_flag=0)
        t_dual0 = time.perf_counter()
        mbs_dual = client.batch_imu_steps(cmds_dual, flush_ai=False, last_only=False, ring_batch_size=27)
        wall_dual = time.perf_counter() - t_dual0

        # 4c. Single-nav use_external_nav=1 (float64 so3_eskf -> GNC FC) full telemetry & 32-cmd ring
        cmds_ext = build_r5f_cmds(n_dyn, step_base=20000, extra_flag=IMU_NAV_FLAG_GNC_EXT_NAV)
        t_ext0 = time.perf_counter()
        mbs_ext = client.batch_imu_steps(cmds_ext, flush_ai=False, last_only=False, ring_batch_size=27)
        wall_ext = time.perf_counter() - t_ext0

        cmds_ext_32 = build_r5f_cmds(n_dyn, step_base=30000, extra_flag=IMU_NAV_FLAG_GNC_EXT_NAV)
        t_ext32_0 = time.perf_counter()
        mbs_ext_32 = client.batch_imu_steps(cmds_ext_32, flush_ai=False, last_only=True, ring_batch_size=32)
        wall_ext_32 = time.perf_counter() - t_ext32_0

        # 4d. Single-nav float32 clamped GNC ESKF (full telemetry, 27-cmd compact MTU fast, and 32-cmd ring fast)
        cmds_f32 = build_r5f_cmds(n_dyn, step_base=40000, extra_flag=IMU_NAV_FLAG_GNC_SINGLE_F32)
        t_f32_0 = time.perf_counter()
        mbs_f32 = client.batch_imu_steps(cmds_f32, flush_ai=False, last_only=False, ring_batch_size=27)
        wall_f32_full = time.perf_counter() - t_f32_0

        cmds_f32_lo = build_r5f_cmds(n_dyn, step_base=50000, extra_flag=IMU_NAV_FLAG_GNC_SINGLE_F32)
        t_f32_lo0 = time.perf_counter()
        _ = client.batch_imu_steps(cmds_f32_lo, flush_ai=False, last_only=True, ring_batch_size=27)
        wall_f32_lo = time.perf_counter() - t_f32_lo0

        cmds_f32_32 = build_r5f_cmds(n_dyn, step_base=60000, extra_flag=IMU_NAV_FLAG_GNC_SINGLE_F32)
        t_f32_320 = time.perf_counter()
        mbs_f32_32 = client.batch_imu_steps(cmds_f32_32, flush_ai=False, last_only=True, ring_batch_size=32)
        wall_f32_32 = time.perf_counter() - t_f32_320

        # Verify bit-exact parity of Dual-Nav Compact Batch vs Legacy Single-Step (150 steps)
        max_pos_diff_dual = 0.0
        for a, b in zip(mbs_leg[1:], mbs_dual[1 : n_par + 1]):
            dp = float(np.linalg.norm(np.array(a.pos_m) - np.array(b.pos_m)))
            max_pos_diff_dual = max(max_pos_diff_dual, dp)

        # Compare Single-Nav F32 vs Single-Nav EXT_NAV=1 (float64 so3_eskf reference) & Truth at touchdown
        end_true = truth["pos_w"][i1 - 1]
        end_err_ext_m = float(np.linalg.norm(np.array(mbs_ext[-1].pos_m) - end_true))
        end_err_f32_m = float(np.linalg.norm(np.array(mbs_f32[-1].pos_m) - end_true))
        ring32_vs_full_diff_m = float(np.linalg.norm(np.array(mbs_f32_32[-1].pos_m) - np.array(mbs_f32[-1].pos_m)))

        step_f32 = mbs_f32[1:]
        step_ext = mbs_ext[1:]
        thr_diffs = []
        gim_diffs_deg = []
        for a, b in zip(step_ext, step_f32):
            ta = struct.unpack("<f", struct.pack("<I", a.reserved_tail[3]))[0]
            tb = struct.unpack("<f", struct.pack("<I", b.reserved_tail[3]))[0]
            ga = math.degrees(struct.unpack("<f", struct.pack("<I", a.reserved_tail[4]))[0])
            gb = math.degrees(struct.unpack("<f", struct.pack("<I", b.reserved_tail[4]))[0])
            thr_diffs.append(abs(ta - tb))
            gim_diffs_deg.append(abs(ga - gb))

        # Subsample 240 points across the 48.00 s 100 Hz descent for Plotly 3D & control traces
        idx_sub = np.arange(0, n_dyn, 20)
        r5f_f32_pos = np.array([step_f32[i].pos_m for i in idx_sub], dtype=np.float64)
        r5f_ext_pos = np.array([step_ext[i].pos_m for i in idx_sub], dtype=np.float64)
        r5f_f32_thr = [round(struct.unpack("<f", struct.pack("<I", step_f32[i].reserved_tail[3]))[0], 4) for i in idx_sub]
        r5f_ext_thr = [round(struct.unpack("<f", struct.pack("<I", step_ext[i].reserved_tail[3]))[0], 4) for i in idx_sub]
        r5f_f32_gimy = [
            round(math.degrees(struct.unpack("<f", struct.pack("<I", step_f32[i].reserved_tail[4]))[0]), 4)
            for i in idx_sub
        ]
        r5f_ext_gimy = [
            round(math.degrees(struct.unpack("<f", struct.pack("<I", step_ext[i].reserved_tail[4]))[0]), 4)
            for i in idx_sub
        ]
        true_pos = truth["pos_w"][i0 + idx_sub]

        receipt["r5f_ipc"] = {
            "n_steps_dynamic": n_dyn,
            "n_cmds_total": len(cmds_dual),
            "dt_s": 0.01,
            "sim_duration_s": round(sim_dur_s, 2),
            "t_window_s": [round(float(truth["t"][i0]), 2), round(float(truth["t"][i1 - 1]), 2)],
            "legacy_150_wall_s": round(wall_leg_150, 3),
            "legacy_ms_per_step": round(ms_per_step_leg, 3),
            "legacy_ftrt_100hz_x": leg_ftrt_100hz_x,
            "dual_compact_wall_s": round(wall_dual, 3),
            "dual_compact_ftrt_100hz_x": round(sim_dur_s / wall_dual, 1),
            "dual_vs_legacy_pos_diff_m": max_pos_diff_dual,
            "ext_nav_full_wall_s": round(wall_ext, 3),
            "ext_nav_full_ftrt_100hz_x": round(sim_dur_s / wall_ext, 1),
            "ext_nav_ring32_wall_s": round(wall_ext_32, 3),
            "ext_nav_ring32_ftrt_100hz_x": round(sim_dur_s / wall_ext_32, 1),
            "ext_nav_gnc_max_us": round(mbs_ext_32[-1].reserved_tail[2] * 0.1, 1),
            "ext_nav_end_pos_err_m": round(end_err_ext_m, 4),
            "single_f32_full_wall_s": round(wall_f32_full, 3),
            "single_f32_full_ftrt_100hz_x": round(sim_dur_s / wall_f32_full, 1),
            "single_f32_compact27_wall_s": round(wall_f32_lo, 3),
            "single_f32_compact27_ftrt_100hz_x": round(sim_dur_s / wall_f32_lo, 1),
            "single_f32_ring32_wall_s": round(wall_f32_32, 3),
            "single_f32_ring32_ftrt_100hz_x": round(sim_dur_s / wall_f32_32, 1),
            "single_f32_gnc_max_us": round(mbs_f32_32[-1].reserved_tail[2] * 0.1, 1),
            "single_f32_end_pos_err_m": round(end_err_f32_m, 4),
            "ring32_vs_full_pos_diff_m": round(ring32_vs_full_diff_m, 6),
            "f32_vs_ext_rms_thr_diff": round(float(np.sqrt(np.mean(np.square(thr_diffs)))), 5),
            "f32_vs_ext_rms_gim_diff_deg": round(float(np.sqrt(np.mean(np.square(gim_diffs_deg)))), 4),
            "traj": {
                "t_s": np.round(truth["t"][i0 + idx_sub], 2).tolist(),
                "true_e": np.round(true_pos[:, 0], 2).tolist(),
                "true_n": np.round(true_pos[:, 1], 2).tolist(),
                "true_u": np.round(true_pos[:, 2], 2).tolist(),
                "ext_e": np.round(r5f_ext_pos[:, 0], 2).tolist(),
                "ext_n": np.round(r5f_ext_pos[:, 1], 2).tolist(),
                "ext_u": np.round(r5f_ext_pos[:, 2], 2).tolist(),
                "r5f_e": np.round(r5f_f32_pos[:, 0], 2).tolist(),
                "r5f_n": np.round(r5f_f32_pos[:, 1], 2).tolist(),
                "r5f_u": np.round(r5f_f32_pos[:, 2], 2).tolist(),
                "ext_throttle": r5f_ext_thr,
                "f32_throttle": r5f_f32_thr,
                "ext_gimbal_y_deg": r5f_ext_gimy,
                "f32_gimbal_y_deg": r5f_f32_gimy,
            },
        }
        print(
            f"  Legacy single-step      : {ms_per_step_leg:.3f} ms/step ({leg_ftrt_100hz_x:.2f}x RT @ 100 Hz)\n"
            f"  Dual-Nav 27-cmd compact : {wall_dual:.3f}s ({sim_dur_s/wall_dual:.1f}x RT) | legacy diff={max_pos_diff_dual:.2e} m\n"
            f"  Single-Nav EXT_NAV=1    : {wall_ext_32:.3f}s 32-ring ({sim_dur_s/wall_ext_32:.1f}x RT) | end_err={end_err_ext_m:.4f} m | GNC WCET={receipt['r5f_ipc']['ext_nav_gnc_max_us']} us\n"
            f"  Single-Nav F32 (full)   : {wall_f32_full:.3f}s ({sim_dur_s/wall_f32_full:.1f}x RT) | end_err={end_err_f32_m:.4f} m\n"
            f"  Single-Nav F32 (27-MTU) : {wall_f32_lo:.3f}s ({sim_dur_s/wall_f32_lo:.1f}x RT)\n"
            f"  Single-Nav F32 (32-ring): {wall_f32_32:.3f}s ({sim_dur_s/wall_f32_32:.1f}x RT) | GNC WCET={receipt['r5f_ipc']['single_f32_gnc_max_us']} us"
        )

    # 5. Workflow 1: Live HOOTL Cockpit continuous-silicon FTRT benchmark across 250 / 200 / 125 kHz
    print(f"\n=== Workflow 1: Live HOOTL Cockpit FTRT (mars_moi_fleet @ {pl_clk_hz/1e6:.0f} MHz, II={ii_min}) ===")
    for web_p, (fs_hil_arg, warps) in zip(
        (8992, 8993, 8995),
        [(250000, [45, 75]), (200000, [60, 95]), (125000, [85, 120, 150])],
    ):
        base_url = f"http://127.0.0.1:{web_p}"
        proc = subprocess.Popen(
            [
                str(REPO / ".venv" / "bin" / "python"),
                str(REPO / "host" / "imu_live_web.py"),
                "--host", "192.168.1.10",
                "--port", "5000",
                "--web-port", str(web_p),
                "--fs-hil-hz", str(fs_hil_arg),
                "--no-browser",
            ],
            cwd=str(REPO),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(30):
                try:
                    with urllib.request.urlopen(f"{base_url}/api/state?slim=1", timeout=1.0) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.25)

            req = urllib.request.Request(
                f"{base_url}/api/config",
                data=json.dumps({"scenario": "mars_moi_fleet", "paused": False, "time_warp": warps[0]}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as r:
                _ = r.read()
            time.sleep(1.5)

            for warp in warps:
                req = urllib.request.Request(
                    f"{base_url}/api/config",
                    data=json.dumps({"time_warp": warp}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as r:
                    _ = r.read()
                time.sleep(1.3)
                with urllib.request.urlopen(f"{base_url}/api/state?slim=1", timeout=3.0) as r:
                    st_j = json.loads(r.read().decode())
                frame_ms = float(st_j.get("frame_ms", 0.0))
                hw_ms = float(st_j.get("hw_ms", 0.0))
                row = {
                    "fs_hil_hz": float(st_j.get("fs_hil_hz", fs_hil_arg)),
                    "warp": warp,
                    "continuous_silicon": bool(st_j.get("continuous_silicon", False)),
                    "ftrt_x": float(st_j.get("ftrt_x", 0.0)),
                    "hw_ftrt_x": float(st_j.get("hw_ftrt_x", 0.0)),
                    "hw_max_ftrt_x": float(st_j.get("hw_max_ftrt_x", 0.0)),
                    "frame_ms": round(frame_ms, 2),
                    "hw_ms": round(hw_ms, 2),
                    "py_ms": round(max(0.0, frame_ms - hw_ms), 2),
                    "t_s": float(st_j.get("t_s", 0.0)),
                }
                receipt["cockpit_ftrt"].append(row)
                print(
                    f"  Cockpit fs={fs_hil_arg//1000}k warp={warp:3d}x | cont_si={row['continuous_silicon']} | "
                    f"ftrt={row['ftrt_x']:.2f}x (hw={row['hw_ftrt_x']:.2f}x / max={row['hw_max_ftrt_x']:.2f}x) | "
                    f"frame={row['frame_ms']}ms hw={row['hw_ms']}ms py={row['py_ms']}ms | t={row['t_s']}s"
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except Exception:
                proc.kill()

    # Restore post-boot 1 MHz defaults on Axes 1 & 2 so single-axis smoke tests run cleanly
    with ZUBoardClient("192.168.1.10", 5000, timeout=5.0) as client:
        for ax in (1, 2):
            client.reg_write(0x00, 0x20 | (ax << 13))
            client.reg_write(0x0C, 47244640)
            for off in range(0x54, 0x9C, 4):
                client.reg_write(off, 0)
            client.reg_write(0xB0, 0)
        client.reg_write(0x00, 0x1E)

    OUT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved complete Tier 3 silicon receipt -> {OUT_PATH}")


if __name__ == "__main__":
    main()
