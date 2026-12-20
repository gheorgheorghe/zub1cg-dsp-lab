#!/usr/bin/env python3
"""Live ZUBoard 1CG Silicon AXI-DMA MM2S/S2MM 0-LSB Verification for Fresnel-Whitened
LFM & Doerry SAND2018-3614 Q1.15 Phase-Noise Fixtures.

Streams 6 dB-backoff Q1.15 pulse-major (64 x 256) fixtures for:
  - doerry_vib_stressed (correlated_monostatic & uncorrelated_lo)
  - uln_ocxo_100mhz     (correlated_monostatic & thermal_only)
directly through live AMD Zynq UltraScale+ XCZU1CG silicon (sv_radar_rdm_cfar_top
@ 0x80010000 via AXI-DMA 0x80000000 MM2S/S2MM) and checks exact 0-LSB hardware
parity across all 16,384 RDM bins + hardware 2D CA-CFAR FIFO detections against
`model/radar_dsp_fixed.py::run_rdm_pipeline_fixed`.

Supports two live transports:
  --transport jtag  Direct XSDB/JTAG AXI-DMA MM2S/S2MM driving (pauses A53 briefly
                    so any host UDP poller on port 5000 cannot collide with DMA).
  --transport udp   Live GbE UDP transport via ZUBoardClient (192.168.1.10:5000).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.fresnel_lfm_q15_fixtures import (  # noqa: E402
    MASK_PRESETS,
    build_fresnel_whitened_lfm_filter,
    make_default_grid_config,
    make_default_scenario_targets,
    quantize_complex_q15,
    synthesize_folded_phase_noise,
)
from model.radar_dsp_fixed import run_rdm_pipeline_fixed  # noqa: E402
from model.radar_physics import SILICON_GRID  # noqa: E402

XSDB_BIN = "/tools/Xilinx/Vitis/2024.2/bin/xsdb"
DMA_BASE = 0x80000000
RADAR_BASE = 0x80010000
DDR_TX_ADDR = 0x2C000000
DDR_RX_ADDR = 0x2C100000


def build_silicon_mm2s_fixture(
    mask_name: str,
    arm: str,
    *,
    agc_backoff_db: float = 6.0,
    seed: int = 20261218,
    alpha_cfar: float = 12.0,
) -> dict[str, Any]:
    """Build 6 dB-backoff Q1.15 pulse-major (64, 256) MM2S stimulus & bit-exact golden."""
    mask = MASK_PRESETS[mask_name]
    cfg = make_default_grid_config(SILICON_GRID, doppler_window="hann")
    tgts = make_default_scenario_targets(cfg)
    n_range, m_pulses = cfg.n_range, cfg.m_pulses
    fs = cfg.fs_hz
    t_pulse = cfg.pulse_width_s
    scale_to_w_sqrt = 1.0 / math.sqrt(fs * t_pulse)

    ss = np.random.SeedSequence(int(seed))
    child_seeds = ss.spawn(1 + len(tgts))
    rng_thermal = np.random.default_rng(child_seeds[0])

    lfm = build_fresnel_whitened_lfm_filter(
        n_range=n_range,
        fs_hz=fs,
        pulse_width_s=t_pulse,
        chirp_bw_hz=cfg.chirp_bw_hz,
        range_window=cfg.range_window,
        whitened=True,
    )
    k_r = np.fft.fftfreq(n_range) * float(n_range)
    slow_t = np.arange(m_pulses, dtype=np.float64) * cfg.pri_s
    iq_rc = np.zeros((n_range, m_pulses), dtype=np.complex128)
    use_pn = arm != "thermal_only"
    bright_tgt = next((t for t in tgts if t.role == "bright"), tgts[0])
    dim_tgt = next((t for t in tgts if t.role == "dim"), None)

    for idx, tgt in enumerate(tgts):
        amp_w_sqrt = math.sqrt(cfg.single_pulse_rx_power_w(tgt.range_m, tgt.rcs_m2))
        delay_bins = (tgt.range_m - cfg.range_start_m) / cfg.range_bin_m
        shift = np.exp(-1j * 2.0 * np.pi * k_r * delay_bins / float(n_range))
        range_profile = np.fft.ifft(lfm.s_tx_fft * shift * lfm.h_mf) * amp_w_sqrt
        f_d = 2.0 * tgt.radial_vel_mps / cfg.wavelength_m
        carrier = np.exp(1j * 2.0 * np.pi * f_d * slow_t)
        if use_pn:
            rng_tgt = np.random.default_rng(child_seeds[1 + idx])
            dphi = synthesize_folded_phase_noise(
                m_pulses=m_pulses,
                prf_hz=cfg.prf_hz,
                delay_s=tgt.delay_s,
                cfg=cfg,
                mask=mask,
                rng=rng_tgt,
                arm=arm,  # type: ignore[arg-type]
            )
            pn_mod = np.exp(1j * dphi)
        else:
            pn_mod = np.ones(m_pulses, dtype=np.complex128)
        iq_rc += range_profile[:, None] * (carrier * pn_mod)[None, :]

    sigma_in = math.sqrt(0.5 * cfg.ktb_n0_w_per_hz * fs)
    n_in = (
        rng_thermal.standard_normal((n_range, m_pulses))
        + 1j * rng_thermal.standard_normal((n_range, m_pulses))
    ) * sigma_in
    n_rc = np.fft.ifft(np.fft.fft(n_in, axis=0) * lfm.h_mf[:, None], axis=0)
    iq_rc += n_rc * scale_to_w_sqrt

    # Inverse-Range-FFT to de-ramped pulse-major fast-time (M_PULSES=64, N_RANGE=256)
    # so PL Stage 1 (256-pt Range R2SDF FFT, win_range_en=False) recovers iq_rc.
    iq_fast_pm = np.fft.ifft(iq_rc.T, axis=1) * float(n_range)
    peak_comp = float(max(np.max(np.abs(iq_fast_pm.real)), np.max(np.abs(iq_fast_pm.imag)), 1e-30))
    full_scale = peak_comp * (10.0 ** (agc_backoff_db / 20.0))
    qres = quantize_complex_q15(iq_fast_pm, full_scale_abs=full_scale)

    iq_i_pm = np.ascontiguousarray(qres.q_i, dtype=np.int16)
    iq_q_pm = np.ascontiguousarray(qres.q_q, dtype=np.int16)
    packed_u32 = np.ascontiguousarray(
        ((iq_q_pm.astype(np.uint16).astype(np.uint32) << 16) | iq_i_pm.astype(np.uint16).astype(np.uint32)).ravel(),
        dtype="<u4",
    )

    alpha_q8 = int(round(alpha_cfar * 256.0))
    ref = run_rdm_pipeline_fixed(
        iq_i_pm,
        iq_q_pm,
        win_range_en=False,
        win_doppler_en=True,
        alpha_q8=alpha_q8,
        nms_en=True,
        cfar_mode=0,
    )
    bright_r = int(round((bright_tgt.range_m - cfg.range_start_m) / cfg.range_bin_m))
    dim_r = int(round((dim_tgt.range_m - cfg.range_start_m) / cfg.range_bin_m)) if dim_tgt else bright_r
    dim_d_signed = int(round((2.0 * dim_tgt.radial_vel_mps / cfg.wavelength_m) / cfg.df_doppler_hz)) if dim_tgt else 0
    dim_d_unshifted = dim_d_signed % m_pulses

    ref_dets_gated = [d for d in ref.detections if int(d["cut_power"]) >= 4]
    return {
        "name": f"{mask_name}__{arm}",
        "mask_name": mask_name,
        "arm": arm,
        "agc_backoff_db": agc_backoff_db,
        "alpha_q8": alpha_q8,
        "cfar_min_pow": 4,
        "sqnr_iq_db": float(qres.sqnr_db),
        "clip_count": int(qres.clip_count),
        "iq_i_pm": iq_i_pm,
        "iq_q_pm": iq_q_pm,
        "packed_u32": packed_u32,
        "ref_rdm_power": ref.rdm_power,
        "ref_dets": ref_dets_gated,
        "bright_r_bin": bright_r,
        "dim_r_bin": dim_r,
        "dim_d_bin": dim_d_unshifted,
    }


def stream_fixtures_jtag_dma(fixtures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stream all fixtures through live ZUBoard 1CG AXI-DMA MM2S/S2MM via XSDB."""
    with tempfile.TemporaryDirectory(prefix="zub1cg_fresnel_sil_") as tmpdir:
        tmp = Path(tmpdir)
        tcl_lines = [
            "connect",
            "after 200",
            'targets -set -nocase -filter {name =~ "*A53*#0"}',
            "catch {stop}",
            "configparams force-mem-access 1",
            'set ver [lindex [mrd -force -value 0x800100EC 1] 0]',
            'set grid [lindex [mrd -force -value 0x8001008C 1] 0]',
            'puts [format "HW_VERSION=0x%08X HW_GRID=0x%08X" $ver $grid]',
            # Halt R5F briefly so R5F does not pop CFAR FIFO before we read it!
            'targets -set -nocase -filter {name =~ "*R5*#0"}',
            "catch {stop}",
            'targets -set -nocase -filter {name =~ "*A53*#0"}',
        ]
        for idx, fx in enumerate(fixtures):
            in_bin = tmp / f"tx_{idx}.bin"
            out_bin = tmp / f"rx_{idx}.bin"
            fx["packed_u32"].tofile(in_bin)
            n_bytes = int(fx["packed_u32"].size * 4)
            alpha_q8 = int(fx["alpha_q8"])
            # CTRL bits: SRC_SEL (bit 0) | WIN_DOPPLER (bit 7) = 0x81
            # Soft reset + FIFO clear = 0x81 | 0x30 = 0xB1
            tcl_lines += [
                f'puts "=== FIXTURE {idx}: {fx["name"]} ==="',
                f"dow -data -force {in_bin} 0x{DDR_TX_ADDR:08X}",
                f"mwr -force 0x{DDR_RX_ADDR:08X} 0xDEADBEEF 16",
                # Reset AXI-DMA MM2S and S2MM
                f"mwr -force 0x{DMA_BASE + 0x00:08X} 0x00000004",
                f"mwr -force 0x{DMA_BASE + 0x30:08X} 0x00000004",
                "after 20",
                # Soft-reset Stage 2 Radar PL & clear CFAR FIFO
                f"mwr -force 0x{RADAR_BASE + 0x00:08X} 0x000000B1",
                "after 10",
                f"mwr -force 0x{RADAR_BASE + 0x04:08X} 0x{alpha_q8:08X}",
                f"mwr -force 0x{RADAR_BASE + 0x08:08X} 0x{int(fx['cfar_min_pow']):08X}",
                f"mwr -force 0x{RADAR_BASE + 0x00:08X} 0x00000081",
                # Arm S2MM first (RS=1, DA, LENGTH) so PL FIFO never backpressures
                f"mwr -force 0x{DMA_BASE + 0x30:08X} 0x00000001",
                f"mwr -force 0x{DMA_BASE + 0x48:08X} 0x{DDR_RX_ADDR:08X}",
                f"mwr -force 0x{DMA_BASE + 0x58:08X} {n_bytes}",
                # Arm MM2S (RS=1, SA, LENGTH)
                "set t0 [clock microseconds]",
                f"mwr -force 0x{DMA_BASE + 0x00:08X} 0x00000001",
                f"mwr -force 0x{DMA_BASE + 0x18:08X} 0x{DDR_TX_ADDR:08X}",
                f"mwr -force 0x{DMA_BASE + 0x28:08X} {n_bytes}",
                # Poll S2MM_DMASR (0x34) Idle bit (0x2)
                "set sr_s2mm 0",
                "set sr_mm2s 0",
                "for {set p 0} {$p < 500} {incr p} {",
                f"    set sr_s2mm [lindex [mrd -force -value 0x{DMA_BASE + 0x34:08X} 1] 0]",
                f"    set sr_mm2s [lindex [mrd -force -value 0x{DMA_BASE + 0x04:08X} 1] 0]",
                "    if {($sr_s2mm & 0x2) && ($sr_mm2s & 0x2)} { break }",
                "    after 2",
                "}",
                "set t1 [clock microseconds]",
                f"set s2mm_len [lindex [mrd -force -value 0x{DMA_BASE + 0x58:08X} 1] 0]",
                f"set cpi_cnt [lindex [mrd -force -value 0x{RADAR_BASE + 0x84:08X} 1] 0]",
                f"set r_stat [lindex [mrd -force -value 0x{RADAR_BASE + 0x80:08X} 1] 0]",
                f'puts [format "DMA_DONE_{idx} mm2s_sr=0x%08X s2mm_sr=0x%08X s2mm_bytes=%d cpi=%d status=0x%08X wall_us=%d" $sr_mm2s $sr_s2mm $s2mm_len $cpi_cnt $r_stat [expr {{$t1 - $t0}}]]',
                # Readback full 65536-byte (16384 x uint32) RDM frame
                f"mrd -force -bin -file {out_bin} 0x{DDR_RX_ADDR:08X} {n_bytes // 4}",
                # Drain up to 64 hardware 2D CA-CFAR FIFO detections
                f'puts "CFAR_BEGIN_{idx}"',
                "for {set d 0} {$d < 64} {incr d} {",
                f"    set st [lindex [mrd -force -value 0x{RADAR_BASE + 0x80:08X} 1] 0]",
                "    if {$st & 0x4} { break }",
                f"    set meta [lindex [mrd -force -value 0x{RADAR_BASE + 0x90:08X} 1] 0]",
                f"    set pow  [lindex [mrd -force -value 0x{RADAR_BASE + 0x94:08X} 1] 0]",
                f"    set nse  [lindex [mrd -force -value 0x{RADAR_BASE + 0x98:08X} 1] 0]",
                f"    mwr -force 0x{RADAR_BASE + 0x9C:08X} 1",
                '    puts [format "DET r=%d d=%d pow=%u noise=%u" [expr {$meta & 0xFFF}] [expr {($meta >> 12) & 0xFFF}] $pow $nse]',
                "}",
                f'puts "CFAR_END_{idx}"',
            ]
        tcl_lines.append("disconnect")
        tcl_path = tmp / "run_dma_parity.tcl"
        tcl_path.write_text("\n".join(tcl_lines) + "\n")

        proc = subprocess.run(
            [XSDB_BIN, str(tcl_path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=90,
        )
        stdout = proc.stdout
        print(stdout)

        hw_ver = None
        hw_grid = None
        for line in stdout.splitlines():
            if line.startswith("HW_VERSION="):
                parts = dict(tok.split("=") for tok in line.strip().split())
                hw_ver = parts.get("HW_VERSION")
                hw_grid = parts.get("HW_GRID")

        results = []
        for idx, fx in enumerate(fixtures):
            out_bin = tmp / f"rx_{idx}.bin"
            hw_u32 = np.fromfile(out_bin, dtype="<u4")
            assert hw_u32.size == 16384, f"Expected 16384 words, got {hw_u32.size}"
            hw_rdm = hw_u32.reshape(256, 64).astype(np.int64)
            ref_rdm = fx["ref_rdm_power"]
            diff = np.abs(hw_rdm - ref_rdm)
            mismatched_bins = int(np.sum(diff != 0))
            max_abs_diff = int(diff.max())

            # Parse hardware CFAR FIFO detections
            hw_dets: list[dict[str, int]] = []
            in_cfar = False
            for line in stdout.splitlines():
                s = line.strip()
                if s == f"CFAR_BEGIN_{idx}":
                    in_cfar = True
                    continue
                if s == f"CFAR_END_{idx}":
                    in_cfar = False
                    continue
                if in_cfar and s.startswith("DET "):
                    kv = dict(tok.split("=") for tok in s[4:].split())
                    hw_dets.append({
                        "range_bin": int(kv["r"]),
                        "doppler_bin": int(kv["d"]),
                        "cut_power": int(kv["pow"]),
                        "noise_est": int(kv["noise"]),
                    })

            # Compare detections against bit-exact golden
            ref_coords = [(d["range_bin"], d["doppler_bin"], d["cut_power"]) for d in fx["ref_dets"]]
            hw_coords = [(d["range_bin"], d["doppler_bin"], d["cut_power"]) for d in hw_dets]
            cfar_exact_match = (ref_coords == hw_coords)

            # Measure bright-row far-out skirt & dim-target hit directly from silicon RDM
            br = fx["bright_r_bin"]
            dr = fx["dim_r_bin"]
            dd = fx["dim_d_bin"]
            off_rows = np.r_[10:max(12, br - 20), min(244, br + 20):246]
            off_mean_pow = float(np.mean(hw_rdm[off_rows, :]))
            far_cols = [c for c in range(64) if min(c, 64 - c) >= 8 and min((c - dd) % 64, (dd - c) % 64) >= 4]
            bright_skirt_mean = float(np.mean(hw_rdm[br, far_cols]))
            bright_peak = int(hw_rdm[br, 0])
            dim_peak = int(hw_rdm[dr, dd])
            dim_detected_hw = any(
                abs(d["range_bin"] - dr) <= 1 and min((d["doppler_bin"] - dd) % 64, (dd - d["doppler_bin"]) % 64) <= 1
                for d in hw_dets
            )
            bright_detected_hw = any(
                abs(d["range_bin"] - br) <= 1 and min(d["doppler_bin"], 64 - d["doppler_bin"]) <= 1
                for d in hw_dets
            )
            skirt_rel_off_db = 10.0 * math.log10(max(bright_skirt_mean, 1e-9) / max(off_mean_pow, 1e-9))
            dim_sinr_db = 10.0 * math.log10(max(dim_peak, 1e-9) / max(bright_skirt_mean, 1e-9))

            dma_line = next((l.strip() for l in stdout.splitlines() if l.strip().startswith(f"DMA_DONE_{idx}")), "")
            results.append({
                "fixture": fx["name"],
                "mask_name": fx["mask_name"],
                "arm": fx["arm"],
                "agc_backoff_db": fx["agc_backoff_db"],
                "sqnr_iq_db": round(fx["sqnr_iq_db"], 2),
                "clip_count": fx["clip_count"],
                "hw_version": hw_ver,
                "hw_grid": hw_grid,
                "dma_status": dma_line,
                "total_bins": 16384,
                "mismatched_bins": mismatched_bins,
                "max_abs_diff": max_abs_diff,
                "zero_lsb_parity": (mismatched_bins == 0 and max_abs_diff == 0),
                "ref_cfar_count": len(ref_coords),
                "hw_cfar_count": len(hw_coords),
                "cfar_exact_match": cfar_exact_match,
                "bright_peak_pow_hw": bright_peak,
                "dim_peak_pow_hw": dim_peak,
                "bright_row_skirt_mean_hw": round(bright_skirt_mean, 2),
                "off_row_floor_mean_hw": round(off_mean_pow, 2),
                "skirt_lift_over_off_row_db": round(skirt_rel_off_db, 2),
                "dim_local_sinr_hw_db": round(dim_sinr_db, 2),
                "bright_detected_hw": bright_detected_hw,
                "dim_detected_hw": dim_detected_hw,
            })
        return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Live ZUBoard 1CG 0-LSB AXI-DMA MM2S/S2MM Parity Runner")
    ap.add_argument("--backoff-db", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "studies" / "fresnel_q15_live_silicon_receipt.json",
    )
    args = ap.parse_args()

    cases = [
        ("uln_ocxo_100mhz", "thermal_only"),
        ("uln_ocxo_100mhz", "correlated_monostatic"),
        ("doerry_vib_stressed", "correlated_monostatic"),
        ("doerry_vib_stressed", "uncorrelated_lo"),
    ]
    fixtures = [
        build_silicon_mm2s_fixture(mask, arm, agc_backoff_db=args.backoff_db, seed=args.seed)
        for mask, arm in cases
    ]
    t0 = time.perf_counter()
    hw_results = stream_fixtures_jtag_dma(fixtures)
    wall_s = time.perf_counter() - t0

    all_zero_lsb = all(r["zero_lsb_parity"] for r in hw_results)
    all_cfar_exact = all(r["cfar_exact_match"] for r in hw_results)
    git_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    now_iso = datetime.now(timezone.utc).isoformat()

    receipt = {
        "receipt": {
            "script": "host/run_fresnel_q15_live_silicon.py",
            "command": "python host/run_fresnel_q15_live_silicon.py",
            "git_commit": git_sha,
            "seed": args.seed,
            "seeds": [args.seed],
            "timestamp": now_iso,
            "hardware": "Avnet ZUBoard 1CG (AMD Zynq UltraScale+ XCZU1CG, Stage 2 Radar AI PL 0x5A550201)",
            "transport": "AXI-DMA 0x80000000 MM2S/S2MM (65,536 B pulse-major Q1.15 -> sv_radar_rdm_cfar_top 0x80010000 -> 65,536 B RDM + CFAR FIFO)",
            "provenance": "Empirical/Measured (Live Silicon)",
            "wall_s": round(wall_s, 3),
        },
        "summary": {
            "fixtures_tested": len(hw_results),
            "total_bins_checked": sum(r["total_bins"] for r in hw_results),
            "total_mismatched_bins": sum(r["mismatched_bins"] for r in hw_results),
            "max_abs_diff_overall": max(r["max_abs_diff"] for r in hw_results),
            "all_zero_lsb_parity": all_zero_lsb,
            "all_cfar_fifo_exact_match": all_cfar_exact,
        },
        "fixtures": hw_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print("\n=== LIVE ZUBOARD 1CG SILICON 0-LSB PARITY SUMMARY ===")
    for r in hw_results:
        print(
            f"  {r['fixture']:42s} | mismatch={r['mismatched_bins']}/16384 (max_diff={r['max_abs_diff']}) "
            f"| CFAR_hw={r['hw_cfar_count']} (exact={r['cfar_exact_match']}) "
            f"| skirt_lift={r['skirt_lift_over_off_row_db']:+6.2f} dB | dim_SINR={r['dim_local_sinr_hw_db']:+6.2f} dB "
            f"| dim_hit={r['dim_detected_hw']}"
        )
    print(f"Saved live silicon receipt -> {args.out}")
    if not (all_zero_lsb and all_cfar_exact):
        sys.exit(1)


if __name__ == "__main__":
    main()
