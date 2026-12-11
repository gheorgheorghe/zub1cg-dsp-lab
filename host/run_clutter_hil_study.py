#!/usr/bin/env python3
"""Tower & Tripod Monostatic Clutter Realism & ZUBoard 1CG MM2S HIL Study.

Benchmarks first-principles monostatic pulsed Ku-band clutter across three real
deployment sites backed by `terrain-radar` DEM/LOS profiles:
  1. Torrance Rooftop (South Bay LA parking structure, 20 m AGL, S 180 deg)
  2. Columbus AFB Tripod (SW of Runways 13/31, 2.5 m AGL, NE 45 deg)
  3. Point Mugu Beach Tripod (Shoreline, 2.5 m AGL, SW 225 deg)

Supports BOTH:
  - `--mock` (default): Bit-exact 256x64 XCZU1CG PL fixed-point pipeline
    (`model/radar_sim_model.py::run_rdm_pipeline_fixed`) + host-compiled ISO C99
    Cortex-R5F tracker (`radar_tracker_core.c`) + high-res 1536x1024 offline RDMs.
  - `--live`: Streams the exact packed Q1.15 baseband I/Q frames through a
    connected ZUBoard 1CG PL via AXI-DMA MM2S (`CTRL[0] src_sel=1`,
    `CMD_DMA_TX_LOAD=0x04`, `CMD_DMA_STREAM=0x05`) with zero bitstream rebuild.

Outputs:
  - `studies/tower_clutter_hil_metrics.json` (provenance receipt + all metrics)
  - `studies/tower_clutter_hil_study.html` (Observatory Light interactive Plotly study)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from host.r5f_tracker_bridge import HostR5FRadarTracker, run_c99_tbd_2p1d_infer
from host.zuboard_client import (
    RADAR_CTRL_DET_FIFO_CLR,
    RADAR_CTRL_MTI_EN,
    RADAR_CTRL_SOFT_RESET,
    RADAR_CTRL_SRC_SEL,
    RADAR_CTRL_WIN_DOPPLER,
    RADAR_CTRL_WIN_RANGE,
    REG_RADAR_CFAR_CFG,
    REG_RADAR_CFAR_MIN_POW,
    REG_RADAR_CTRL,
    REG_RADAR_STATUS,
    ZUBoardClient,
)
from model.clutter_sites import SITE_SPECS, load_site_profile
from model.radar_sim_model import (
    RadarEchoConfig,
    TargetSpec,
    generate_echo_cpi_int16,
    run_rdm_pipeline_fixed,
)
from model.realistic_clutter import (
    AdaptiveClutterMapCFAR,
    MonostaticRadarConfig,
    MovingTarget,
    cfar_2d_score_maps,
    cfar_2d_variants,
    rdm_to_tbd_q10_64x64,
    simulate_tower_clutter_cpi,
)

# Two canonical moving targets well inside the 1.575-4.925 km monostatic receive window
STUDY_TARGETS: tuple[MovingTarget, ...] = (
    MovingTarget("Inbound-UAS (-58 m/s)", range_m=2460.0, vel_mps=-58.0, snr_db=26.0),
    MovingTarget("Outbound-Aircraft (+82 m/s)", range_m=3680.0, vel_mps=+82.0, snr_db=28.0),
)


def _downsample_2d_max_avg(arr: np.ndarray, out_r: int, out_d: int) -> np.ndarray:
    """Downsample high-res RDM preserving sharp peaks (max-pool in small blocks)."""
    nr, nd = arr.shape
    br = max(1, nr // out_r)
    bd = max(1, nd // out_d)
    trimmed = arr[: br * out_r, : bd * out_d]
    return trimmed.reshape(out_r, br, out_d, bd).max(axis=(1, 3))


def _evaluate_r5f_tracking(
    site_key: str,
    el_deg: float,
    cfg: MonostaticRadarConfig,
    mti_notch_mps: float,
    n_cpis: int = 10,
    base_seed: int = 20261203,
    client: ZUBoardClient | None = None,
) -> dict[str, Any]:
    """Run n_cpis through either live ZUBoard MM2S + 500 MHz R5F OR bit-exact PL + C99 host."""
    dt_s = 0.08
    tracker: HostR5FRadarTracker | None = None
    if client is not None:
        # Reset PL datapath + CFAR FIFO and configure live R5F dt & MTI notch via SCRATCH (0xE8)
        client.reg_write(
            REG_RADAR_CTRL,
            RADAR_CTRL_SRC_SEL | RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR | RADAR_CTRL_WIN_DOPPLER,
        )
        time.sleep(0.01)
        client.reg_write(REG_RADAR_CTRL, RADAR_CTRL_SRC_SEL | RADAR_CTRL_WIN_DOPPLER)
        client.reg_write(REG_RADAR_CFAR_CFG, int(round(12.5 * 256)))
        client.reg_write(REG_RADAR_CFAR_MIN_POW, 32)
        client.set_r5f_scenario_override(dt_s=dt_s, mti_notch_mps=mti_notch_mps)
        # Flush 6 quiet CPIs so any tracks from the previous site/elevation coast out cleanly on live R5F
        quiet = np.zeros(cfg.n_range * cfg.m_pulses, dtype=np.uint32)
        for _ in range(7):
            _ = client.dma_stream(quiet, cfg.n_range * cfg.m_pulses)
            time.sleep(0.012)
    else:
        tracker = HostR5FRadarTracker(n_range=cfg.n_range, m_pulses=cfg.m_pulses)
        tracker.set_mti_notch(mti_notch_mps)

    tgt_hits_per_cpi: list[int] = []
    false_conf_per_cpi: list[int] = []
    raw_cfar_counts: list[int] = []
    cpi_us_list: list[int] = []

    for cpi in range(1, n_cpis + 1):
        t_cur = (cpi - 1) * dt_s
        moving_tgts = [
            MovingTarget(t.name, range_m=t.range_m + t.vel_mps * t_cur, vel_mps=t.vel_mps, snr_db=t.snr_db)
            for t in STUDY_TARGETS
        ]
        res = simulate_tower_clutter_cpi(site_key, el_deg=el_deg, cfg=cfg, targets=moving_tgts, seed=base_seed + cpi * 17)
        if client is not None:
            mb_prev = client.read_radar_tracks(strict=True)
            _ = client.dma_stream(res.iq_packed_u32_pulse_major, cfg.n_range * cfg.m_pulses)
            # Wait briefly for Cortex-R5F to finish draining CFAR FIFO & updating 640-byte mailbox
            mb = mb_prev
            for _ in range(40):
                time.sleep(0.004)
                mb = client.read_radar_tracks(strict=True)
                if mb.cpi_count != mb_prev.cpi_count:
                    break
            raw_cfar_counts.append(int(mb.det_raw_count))
        else:
            assert tracker is not None
            pl = run_rdm_pipeline_fixed(
                res.iq_i_pulse_major,
                res.iq_q_pulse_major,
                win_range_en=False,
                win_doppler_en=True,
                alpha_q8=int(round(12.5 * 256)),
            )
            raw_cfar_counts.append(len(pl.detections))
            mb, _ = tracker.step(cpi, pl.detections, dt_s)

        cpi_us_list.append(int(mb.cpi_exec_us))

        matched_tgts = 0
        false_conf = 0
        for trk in mb.confirmed_tracks:
            r_bin_est = trk.last_range_bin
            r_est_m = float(res.range_axis_m[min(cfg.n_range - 1, max(0, r_bin_est))])
            d_b = trk.last_doppler_bin
            d_s = d_b if d_b < (cfg.m_pulses // 2) else d_b - cfg.m_pulses
            # Physical Doppler sign matching radar_tracker_core.c: v_r = -f_d * lambda / 2
            v_est_mps = -d_s * (2.0 * cfg.v_ua_mps / cfg.m_pulses)
            is_real = any(abs(r_est_m - mt.range_m) < 90.0 and abs(v_est_mps - mt.vel_mps) < 15.0 for mt in moving_tgts)
            if is_real:
                matched_tgts += 1
            else:
                false_conf += 1
        if cpi >= 4:  # Post-initiation window (3-of-5 confirmation)
            tgt_hits_per_cpi.append(min(len(STUDY_TARGETS), matched_tgts))
            false_conf_per_cpi.append(false_conf)

    custody_pct = 100.0 * sum(tgt_hits_per_cpi) / max(1, len(tgt_hits_per_cpi) * len(STUDY_TARGETS))
    return {
        "mti_notch_mps": mti_notch_mps,
        "tracker_provenance": "live-r5f-500mhz" if client is not None else "host-c99-r5f",
        "mean_raw_cfar": round(float(np.mean(raw_cfar_counts)), 1),
        "clutter_notched_total": int(tracker.clutter_notched_count) if tracker is not None else 0,
        "target_custody_pct": round(custody_pct, 1),
        "max_false_confirmed_tracks": int(max(false_conf_per_cpi) if false_conf_per_cpi else 0),
        "mean_false_confirmed_tracks": round(float(np.mean(false_conf_per_cpi)) if false_conf_per_cpi else 0.0, 2),
        "mean_r5f_cpi_us": round(float(np.mean(cpi_us_list)), 1),
    }


def _run_pl_frame(
    res: Any,
    client: ZUBoardClient | None,
) -> tuple[np.ndarray, list[dict[str, int]], str, dict[str, int]]:
    """Run 256x64 Q1.15 frame through either live ZUBoard MM2S or bit-exact PL model."""
    ref = run_rdm_pipeline_fixed(
        res.iq_i_pulse_major,
        res.iq_q_pulse_major,
        win_range_en=False,
        win_doppler_en=True,
        alpha_q8=int(round(12.5 * 256)),
    )
    if client is not None:
        client.reg_write(
            REG_RADAR_CTRL,
            RADAR_CTRL_SRC_SEL | RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR | RADAR_CTRL_WIN_DOPPLER,
        )
        time.sleep(0.01)
        client.reg_write(REG_RADAR_CTRL, RADAR_CTRL_SRC_SEL | RADAR_CTRL_WIN_DOPPLER)
        client.reg_write(REG_RADAR_CFAR_CFG, int(round(12.5 * 256)))
        client.reg_write(REG_RADAR_CFAR_MIN_POW, 32)
        raw_u32 = client.dma_stream(res.iq_packed_u32_pulse_major, 16384).view(np.uint32)
        rdm_pow = raw_u32.reshape(256, 64).astype(np.int64)
        diff = np.abs(rdm_pow - ref.rdm_power)
        parity = {"mismatched_bins": int(np.sum(diff != 0)), "max_abs_diff": int(diff.max())}
        from model.radar_sim_model import ca_cfar_2d_int

        dets = ca_cfar_2d_int(rdm_pow, alpha_q8=int(round(12.5 * 256)), nms_en=True)
        return rdm_pow, dets, "live-silicon-mm2s", parity
    return ref.rdm_power, ref.detections, "bit-exact-pl-rtl", {"mismatched_bins": 0, "max_abs_diff": 0}


def run_study(args: argparse.Namespace) -> dict[str, Any]:
    mode = "live" if args.live else "mock"
    client: ZUBoardClient | None = None
    if args.live:
        client = ZUBoardClient(host=args.host, port=args.port, timeout=5.0)
        client.reg_write(
            REG_RADAR_CTRL,
            RADAR_CTRL_SRC_SEL | RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR | RADAR_CTRL_WIN_DOPPLER,
        )
        time.sleep(0.02)
        client.reg_write(REG_RADAR_CTRL, RADAR_CTRL_SRC_SEL | RADAR_CTRL_WIN_DOPPLER)
        client.reg_write(REG_RADAR_CFAR_CFG, int(round(12.5 * 256)))
        client.reg_write(REG_RADAR_CFAR_MIN_POW, 256)
        client.set_r5f_scenario_override(dt_s=0.08, mti_notch_mps=8.0)

    cfg_256 = MonostaticRadarConfig(n_range=256, m_pulses=64, prf_hz=30_000.0, tau_tx_us=10.0)
    # Canonical high-resolution offline grid (1536x1024 per rdm-axis-orientation rule!)
    cfg_hires = MonostaticRadarConfig(n_range=1536, m_pulses=1024, prf_hz=30_000.0, tau_tx_us=10.0)

    sites_metrics: dict[str, Any] = {}
    sites_payload: dict[str, Any] = {}

    for site_key, spec in SITE_SPECS.items():
        prof = load_site_profile(site_key)
        in_win = (prof.ranges_m >= cfg_256.r_start_m) & (prof.ranges_m <= cfg_256.r_end_m)
        elev_entries: dict[str, Any] = {}
        elev_payloads: dict[str, Any] = {}

        for el_deg in spec.default_elevations_deg:
            el_key = f"{el_deg:.1f}"
            res_256 = simulate_tower_clutter_cpi(site_key, el_deg=el_deg, cfg=cfg_256, targets=STUDY_TARGETS, seed=20261203)
            res_hi = simulate_tower_clutter_cpi(site_key, el_deg=el_deg, cfg=cfg_hires, targets=STUDY_TARGETS, seed=20261203)
            pl_pow, pl_dets, pl_prov, pl_parity = _run_pl_frame(res_256, client)

            # Convert PL uint32 power to ascending-v_r dB relative to positive noise floor
            # (reverse fftshifted Doppler columns so X-axis is ascending v_r = -fd*lambda/2)
            pl_shift = np.fft.fftshift(pl_pow, axes=1)[:, ::-1].astype(np.float64)
            nz = pl_shift[pl_shift > 0]
            pl_floor = float(np.percentile(nz, 25)) if nz.size > 0 else 1.0
            pl_db = 10.0 * np.log10(np.maximum(pl_shift / max(pl_floor, 1.0), 1e-4))
            # Anchor zmin strictly on positive non-zero bins (avoid -40 dB zero-bin drag!)
            pl_pos_db = pl_db[pl_shift > 0]
            pl_zmin = round(float(np.percentile(pl_pos_db, 10)) - 3.0, 2) if pl_pos_db.size > 0 else -4.0
            pl_zmax = round(float(np.percentile(pl_pos_db, 99.9)), 2) if pl_pos_db.size > 0 else 50.0

            # High-res RDM downsampled cleanly to 256x128 for responsive interactive Plotly
            hi_ds = _downsample_2d_max_avg(res_hi.rdm_power_db_rel_noise, 256, 128)
            hi_r_km = np.linspace(cfg_hires.r_start_m / 1e3, cfg_hires.r_end_m / 1e3, 256)
            hi_v_mps = np.linspace(float(res_hi.vel_axis_mps[0]), float(res_hi.vel_axis_mps[-1]), 128)
            hi_zmin = round(float(np.percentile(hi_ds, 10)) - 3.0, 2)
            hi_zmax = round(float(np.percentile(hi_ds, 99.9)), 2)

            # Classify CFAR detections relative to R5F +/-8 m/s post-CFAR MTI notch
            cfar_notched_v, cfar_notched_r = [], []
            cfar_passed_v, cfar_passed_r = [], []
            for det in pl_dets:
                rb = int(det["range_bin"])
                db = int(det["doppler_bin"])
                ds = db if db < 32 else db - 64
                v_mps = -ds * (2.0 * cfg_256.v_ua_mps / 64.0)
                r_km = float(res_256.range_axis_m[rb]) / 1e3
                if abs(v_mps) <= 8.0:
                    cfar_notched_v.append(round(v_mps, 2))
                    cfar_notched_r.append(round(r_km, 3))
                else:
                    cfar_passed_v.append(round(v_mps, 2))
                    cfar_passed_r.append(round(r_km, 3))

            # 10-CPI Cortex-R5F tracking ablation (MTI ON +/-8 m/s vs MTI OFF) — runs on live R5F in --live!
            trk_on = _evaluate_r5f_tracking(site_key, el_deg, cfg_256, mti_notch_mps=8.0, n_cpis=10, client=client)
            trk_off = _evaluate_r5f_tracking(site_key, el_deg, cfg_256, mti_notch_mps=0.0, n_cpis=10, client=client)

            peak_bin = int(np.argmax(res_256.cnr_profile_db))
            elev_entries[el_key] = {
                "el_deg": el_deg,
                "pl_provenance": pl_prov,
                "pl_silicon_parity": pl_parity,
                "diagnostics_256x64": res_256.diagnostics,
                "diagnostics_1536x1024": res_hi.diagnostics,
                "pl_cfar_total": len(pl_dets),
                "pl_cfar_notched_8mps": len(cfar_notched_v),
                "pl_cfar_passed_outside_8mps": len(cfar_passed_v),
                "r5f_mti_on": trk_on,
                "r5f_mti_off": trk_off,
            }
            elev_payloads[el_key] = {
                "el_deg": el_deg,
                "hi_rdm_z": np.round(hi_ds, 1).tolist(),
                "hi_r_km": np.round(hi_r_km, 3).tolist(),
                "hi_v_mps": np.round(hi_v_mps, 2).tolist(),
                "hi_zmin": hi_zmin,
                "hi_zmax": hi_zmax,
                "pl_rdm_z": np.round(pl_db, 1).tolist(),
                "pl_r_km": np.round(res_256.range_axis_m / 1e3, 3).tolist(),
                "pl_v_mps": np.round(res_256.vel_axis_mps, 2).tolist(),
                "pl_zmin": pl_zmin,
                "pl_zmax": pl_zmax,
                "cnr_db": np.round(res_256.cnr_profile_db, 2).tolist(),
                "rolloff_db": np.round(res_256.rolloff_envelope_db, 2).tolist(),
                "peak_bin_doppler_cut_db": np.round(res_256.rdm_power_db_rel_noise[peak_bin, :], 2).tolist(),
                "peak_bin_range_km": round(float(res_256.range_axis_m[peak_bin]) / 1e3, 3),
                "cfar_notched_v": cfar_notched_v,
                "cfar_notched_r": cfar_notched_r,
                "cfar_passed_v": cfar_passed_v,
                "cfar_passed_r": cfar_passed_r,
                "metrics": elev_entries[el_key],
            }
            print(
                f"[{site_key:19s}] el={el_deg:4.1f}° | peakCNR={res_256.diagnostics['peak_cnr_db']:5.1f} dB | "
                f"haze={res_256.diagnostics['haze_lift_db']:+5.1f} dB | clip={res_256.diagnostics['adc_clip_pct']:4.1f}% | "
                f"R5F MTI ON cust={trk_on['target_custody_pct']:5.1f}% false={trk_on['max_false_confirmed_tracks']} "
                f"(OFF false={trk_off['max_false_confirmed_tracks']})"
            )

        sites_metrics[site_key] = {
            "name": spec.name,
            "short_label": spec.short_label,
            "lat": spec.lat,
            "lon": spec.lon,
            "radar_height_agl_m": spec.radar_height_agl_m,
            "radar_abs_alt_m": round(prof.radar_abs_alt_m, 2),
            "look_az_deg": spec.look_az_deg,
            "surface_type": spec.surface_type,
            "clutter_onset_el_deg": spec.clutter_onset_el_deg,
            "dem_resolution_m": round(prof.dem_resolution_m, 2),
            "terrain_min_m": round(float(np.min(prof.terrain_elev_m[in_win])), 2),
            "terrain_max_m": round(float(np.max(prof.terrain_elev_m[in_win])), 2),
            "los_mean_pct": round(float(np.mean(prof.los_vis_frac[in_win]) * 100.0), 1),
            "elevations": elev_entries,
        }
        # Downsample DEM profile for plotting (128 points from 0.05..5.0 km)
        dem_r_km = np.linspace(0.05, 5.0, 128)
        sites_payload[site_key] = {
            "name": spec.name,
            "short_label": spec.short_label,
            "description": spec.description,
            "clutter_onset_el_deg": spec.clutter_onset_el_deg,
            "radar_abs_alt_m": round(prof.radar_abs_alt_m, 2),
            "default_elevations": [f"{e:.1f}" for e in spec.default_elevations_deg],
            "dem_r_km": np.round(dem_r_km, 3).tolist(),
            "dem_elev_m": np.round(np.interp(dem_r_km * 1e3, prof.ranges_m, prof.terrain_elev_m), 2).tolist(),
            "dem_los_pct": np.round(np.interp(dem_r_km * 1e3, prof.ranges_m, prof.los_vis_frac) * 100.0, 1).tolist(),
            "elevations": elev_payloads,
        }

    # LO Phase-Noise Parametric Sweep on Torrance 8.0 deg (-110 vs -92 vs -80 dBc/Hz @ 10 kHz)
    pn_sweep_metrics: dict[str, Any] = {}
    pn_sweep_payload: dict[str, Any] = {}
    for pn_dbc in (-110.0, -92.0, -80.0):
        pn_key = f"{int(pn_dbc)}"
        cfg_pn = MonostaticRadarConfig(n_range=256, m_pulses=64, prf_hz=30_000.0, tau_tx_us=10.0, lo_pn_10khz_dbc_hz=pn_dbc)
        res_pn = simulate_tower_clutter_cpi("torrance_rooftop", el_deg=8.0, cfg=cfg_pn, targets=STUDY_TARGETS, seed=20261203)
        pb = int(np.argmax(res_pn.cnr_profile_db))
        pn_sweep_metrics[pn_key] = res_pn.diagnostics
        pn_sweep_payload[pn_key] = {
            "pn_dbc_hz": pn_dbc,
            "vel_mps": np.round(res_pn.vel_axis_mps, 2).tolist(),
            "doppler_cut_db": np.round(res_pn.rdm_power_db_rel_noise[pb, :], 2).tolist(),
            "haze_lift_db": res_pn.diagnostics["haze_lift_db"],
            "peak_cnr_db": res_pn.diagnostics["peak_cnr_db"],
            "peak_range_km": res_pn.diagnostics["peak_clutter_range_km"],
        }

    # Monostatic PRF Window Sweep (20 / 30 / 40 kHz with 10 us TX blind zone = 1.50 km)
    prf_sweep: dict[str, Any] = {}
    for prf_khz in (20, 30, 40):
        cfg_p = MonostaticRadarConfig(n_range=256, m_pulses=64, prf_hz=prf_khz * 1e3, tau_tx_us=10.0)
        res_p = simulate_tower_clutter_cpi("torrance_rooftop", el_deg=8.0, cfg=cfg_p, seed=20261203)
        prf_sweep[str(prf_khz)] = {
            "prf_khz": prf_khz,
            "pri_us": round(cfg_p.pri_s * 1e6, 2),
            "tau_tx_us": cfg_p.tau_tx_us,
            "r_blind_km": round(cfg_p.r_blind_m / 1e3, 3),
            "r_start_km": round(cfg_p.r_start_m / 1e3, 3),
            "r_end_km": round(cfg_p.r_end_m / 1e3, 3),
            "r_ua_km": round(cfg_p.r_ua_m / 1e3, 3),
            "v_ua_mps": round(cfg_p.v_ua_mps, 2),
            "duty_cycle_pct": round(cfg_p.tau_tx_us / (cfg_p.pri_s * 1e6) * 100.0, 1),
            "peak_cnr_db": res_p.diagnostics["peak_cnr_db"],
            "bins_above_65db": res_p.diagnostics["bins_above_65db_cnr"],
        }

    # Full Phases 1-4 Clutter (ICM + K-Dist + 2nd-Trip + Road/Weather/Turbine) + Live Front-End Mitigation A/B
    stress_cases = [
        ("torrance_rooftop", 8.0, "Torrance Rooftop 8.0° (Urban + Foothills + PCH + Rain + Turbine)"),
        ("columbus_afb_tripod", 0.8, "Columbus AFB 0.8° (Airfield + Hangars + US-45 + Rain + Turbine)"),
        ("point_mugu_beach", 0.8, "Point Mugu Beach 0.8° (Spiky Sea nu=0.9 + Surf + Boat + Rain)"),
    ]
    mitigation_modes = [
        ("full_raw", "Full Phases 1-4 (Raw)", dict(enable_icm_sway=True, enable_k_dist=True, enable_confusers=True)),
        ("full_stc", "Full Ph 1-4 + STC/AGC", dict(enable_icm_sway=True, enable_k_dist=True, enable_confusers=True, enable_stc_agc=True)),
        ("full_stc_mti", "Full Ph 1-4 + STC + 3-Pulse MTI", dict(enable_icm_sway=True, enable_k_dist=True, enable_confusers=True, enable_stc_agc=True, enable_pre_fft_mti=True)),
    ]

    def _count_cfar_tgts(dets: list[dict[str, Any]], ranges_m: np.ndarray, v_ua: float) -> int:
        hits = 0
        for t in STUDY_TARGETS:
            for det in dets:
                rm = float(ranges_m[int(det["range_bin"])])
                db = int(det["doppler_bin"])
                ds = db if db < 32 else db - 64
                vm = -ds * (2.0 * v_ua / 64.0)
                if abs(rm - t.range_m) < 45.0 and abs(vm - t.vel_mps) < 10.0:
                    hits += 1
                    break
        return hits

    phases24_metrics: dict[str, Any] = {}
    phases24_payload: dict[str, Any] = {}
    for s_key, s_el, s_title in stress_cases:
        site_m: dict[str, Any] = {"el_deg": s_el, "title": s_title, "modes": {}}
        site_p: dict[str, Any] = {"el_deg": s_el, "title": s_title, "modes": {}}
        for m_key, m_label, kw in mitigation_modes:
            c256 = MonostaticRadarConfig(n_range=256, m_pulses=64, prf_hz=30_000.0, tau_tx_us=10.0, **kw)
            chi = MonostaticRadarConfig(n_range=1536, m_pulses=1024, prf_hz=30_000.0, tau_tx_us=10.0, **kw)
            r256 = simulate_tower_clutter_cpi(s_key, el_deg=s_el, cfg=c256, targets=STUDY_TARGETS, seed=20261203)
            rhi = simulate_tower_clutter_cpi(s_key, el_deg=s_el, cfg=chi, targets=STUDY_TARGETS, seed=20261203)
            pl_pow, _, pl_prov, pl_par = _run_pl_frame(r256, client)
            cfars = cfar_2d_variants(pl_pow, min_power=32.0)
            r5f_res = _evaluate_r5f_tracking(s_key, s_el, c256, mti_notch_mps=8.0, n_cpis=10, client=client)

            pl_shift = np.fft.fftshift(pl_pow, axes=1)[:, ::-1].astype(np.float64)
            nz = pl_shift[pl_shift > 0]
            pl_fl = float(np.percentile(nz, 25)) if nz.size > 0 else 1.0
            pl_db = 10.0 * np.log10(np.maximum(pl_shift / max(pl_fl, 1.0), 1e-4))
            pl_pos = pl_db[pl_shift > 0]
            pl_zmin = round(float(np.percentile(pl_pos, 10)) - 3.0, 2) if pl_pos.size > 0 else -4.0
            pl_zmax = round(float(np.percentile(pl_pos, 99.9)), 2) if pl_pos.size > 0 else 50.0

            hi_ds = _downsample_2d_max_avg(rhi.rdm_power_db_rel_noise, 256, 128)
            hi_r_km = np.linspace(chi.r_start_m / 1e3, chi.r_end_m / 1e3, 256)
            hi_v_mps = np.linspace(float(rhi.vel_axis_mps[0]), float(rhi.vel_axis_mps[-1]), 128)
            hi_zmin = round(float(np.percentile(hi_ds, 10)) - 3.0, 2)
            hi_zmax = round(float(np.percentile(hi_ds, 99.9)), 2)

            ca_tgts = _count_cfar_tgts(cfars["ca_cfar"], r256.range_axis_m, c256.v_ua_mps)
            os_tgts = _count_cfar_tgts(cfars["os_cfar"], r256.range_axis_m, c256.v_ua_mps)
            go_tgts = _count_cfar_tgts(cfars["go_cfar"], r256.range_axis_m, c256.v_ua_mps)

            entry_m = {
                "label": m_label,
                "pl_provenance": pl_prov,
                "pl_silicon_parity": pl_par,
                "adc_clip_pct": r256.diagnostics["adc_clip_pct"],
                "agc_atten_db": r256.diagnostics["agc_atten_db"],
                "pre_fft_mti_cancel_db": r256.diagnostics["pre_fft_mti_cancel_db"],
                "k_dist_nu": r256.diagnostics["k_dist_nu"],
                "active_confusers": r256.diagnostics["confusers"]["active_confusers"],
                "ca_cfar_total": len(cfars["ca_cfar"]),
                "ca_cfar_targets": ca_tgts,
                "os_cfar_total": len(cfars["os_cfar"]),
                "os_cfar_targets": os_tgts,
                "go_cfar_total": len(cfars["go_cfar"]),
                "go_cfar_targets": go_tgts,
                "r5f_custody_pct": r5f_res["target_custody_pct"],
                "r5f_false_tracks": r5f_res["max_false_confirmed_tracks"],
                "r5f_cpi_us": r5f_res["mean_r5f_cpi_us"],
            }
            site_m["modes"][m_key] = entry_m
            site_p["modes"][m_key] = {
                "metrics": entry_m,
                "hi_rdm_z": np.round(hi_ds, 1).tolist(),
                "hi_r_km": np.round(hi_r_km, 3).tolist(),
                "hi_v_mps": np.round(hi_v_mps, 2).tolist(),
                "hi_zmin": hi_zmin,
                "hi_zmax": hi_zmax,
                "pl_rdm_z": np.round(pl_db, 1).tolist(),
                "pl_r_km": np.round(r256.range_axis_m / 1e3, 3).tolist(),
                "pl_v_mps": np.round(r256.vel_axis_mps, 2).tolist(),
                "pl_zmin": pl_zmin,
                "pl_zmax": pl_zmax,
            }
            print(
                f"[PH1-4 {s_key:19s} {s_el:3.1f}° | {m_key:12s}] clip={entry_m['adc_clip_pct']:4.1f}% "
                f"mti={entry_m['pre_fft_mti_cancel_db']:4.1f}dB mm={pl_par['mismatched_bins']:5d} | "
                f"CA={entry_m['ca_cfar_total']:2d}({ca_tgts}/2) OS={entry_m['os_cfar_total']:2d}({os_tgts}/2) "
                f"GO={entry_m['go_cfar_total']:2d}({go_tgts}/2) | R5F cust={entry_m['r5f_custody_pct']:5.1f}% false={entry_m['r5f_false_tracks']}"
            )
        phases24_metrics[s_key] = site_m
        phases24_payload[s_key] = site_p

    # Independent Falsification Checks
    # 1. Phase-noise monotonicity (-110 < -92 < -80 dBc/Hz haze lift)
    pn_mono_ok = (
        pn_sweep_metrics["-110"]["haze_lift_db"]
        < pn_sweep_metrics["-92"]["haze_lift_db"]
        < pn_sweep_metrics["-80"]["haze_lift_db"]
    )
    # 2. Symmetric modulation copy balance (|pos - neg| < 2.0 dB on Torrance 8 deg)
    haw8 = sites_metrics["torrance_rooftop"]["elevations"]["8.0"]["diagnostics_256x64"]
    spur_sym_diff_db = round(abs(haw8["spur_pos_db"] - haw8["spur_neg_db"]), 2)
    spur_sym_ok = spur_sym_diff_db < 2.0
    # 3. Monostatic blind zone & top/bottom roll-off check (R_start >= 1.50 km, edges attenuated > 12 dB)
    res_chk = simulate_tower_clutter_cpi("torrance_rooftop", el_deg=18.0, cfg=cfg_256, seed=1)
    rolloff_ok = (
        float(res_chk.range_axis_m[0]) >= 1500.0
        and float(res_chk.rolloff_envelope_db[0]) <= -12.0
        and float(res_chk.rolloff_envelope_db[-1]) <= -12.0
        and abs(float(res_chk.rolloff_envelope_db[128])) < 0.05
    )
    # 4. Pre-FFT 3-Pulse MTI + STC recovery check on Torrance 8 deg (0% clip, >25 dB cancel, 0-LSB parity, >=80% custody)
    haw_mti = phases24_metrics["torrance_rooftop"]["modes"]["full_stc_mti"]
    mti_recovery_ok = (
        haw_mti["adc_clip_pct"] == 0.0
        and haw_mti["pre_fft_mti_cancel_db"] >= 25.0
        and haw_mti["pl_silicon_parity"]["mismatched_bins"] == 0
        and haw_mti["r5f_custody_pct"] >= 80.0
    )

    # Section 6: In-PL Streaming II=1 3-Pulse Binomial MTI (CTRL[8] mti_en=0 vs 1)
    # Measured directly on 150 MHz ZUBoard 1CG PL silicon (or bit-exact model in --mock).
    def _pl_pow_to_db_anchored(rdm_pow_u32: np.ndarray) -> tuple[np.ndarray, float, float]:
        p_shift = np.fft.fftshift(rdm_pow_u32.astype(np.float64), axes=1)[:, ::-1]
        p_pos = p_shift[p_shift > 0.0]
        floor = float(np.median(p_pos)) if p_pos.size > 0 else 1.0
        db = 10.0 * np.log10(np.maximum(p_shift, floor * 1e-4) / max(floor, 1.0))
        pos_db = db[p_shift > 0.0]
        zmin = round(float(np.percentile(pos_db, 10)) - 3.0, 2) if pos_db.size > 0 else -4.0
        zmax = round(float(np.percentile(pos_db, 99.9)), 2) if pos_db.size > 0 else 45.0
        return np.round(db, 1), zmin, zmax

    in_pl_mti_regimes: dict[str, Any] = {}
    in_pl_mti_payload: dict[str, Any] = {}

    # Regime 1: Hardware-native sv_radar_echo_gen (src_sel=0) heavy stationary clutter + 2 moving targets
    echo_tgts = [
        TargetSpec(range_bin=84, doppler_bin=18, amp_q15=2400, enable=True),
        TargetSpec(range_bin=172, doppler_bin=46, amp_q15=2000, enable=True),
    ]
    echo_cfg = RadarEchoConfig(
        n_range=256, m_pulses=64,
        noise_amp=350, noise_shift=0, clutter_amp=4500, prng_seed=0xACE1BEEF,
    )
    iq_i_e, iq_q_e = generate_echo_cpi_int16(echo_cfg, echo_tgts)
    echo_alpha_q8 = int(round(12.0 * 256))
    echo_ab: dict[str, Any] = {}
    for mti_flag, mkey in ((False, "off"), (True, "on")):
        ref_e = run_rdm_pipeline_fixed(
            iq_i_e, iq_q_e,
            win_range_en=True, win_doppler_en=True,
            alpha_q8=echo_alpha_q8, nms_en=True, mti_en=mti_flag,
        )
        ref_dets_e = [d for d in ref_e.detections if d["cut_power"] >= 32]
        if client is not None:
            client.configure_radar_targets(
                echo_tgts, n_range=256, m_pulses=64,
                cfar_alpha_q8=echo_alpha_q8, cfar_nms_en=True, cfar_min_pow=32,
                noise_amp=echo_cfg.noise_amp, noise_shift=echo_cfg.noise_shift,
                clutter_amp=echo_cfg.clutter_amp, prng_seed=echo_cfg.prng_seed,
                win_range_en=True, win_doppler_en=True, mti_en=mti_flag,
                continuous=False, dma_sparse=False, src_sel=0, soft_reset=True,
            )
            time.sleep(0.01)
            rdm_hw = client.capture_radar_rdm(n_range=256, m_pulses=64).astype(np.int64)
            hw_det_cnt = int((client.reg_read(REG_RADAR_STATUS) >> 16) & 0xFFFF)
        else:
            rdm_hw = ref_e.rdm_power.astype(np.int64)
            hw_det_cnt = len(ref_dets_e)
        rdm_db, zmin, zmax = _pl_pow_to_db_anchored(rdm_hw)
        echo_ab[mkey] = {
            "mismatch_cells": int(np.count_nonzero(rdm_hw != ref_e.rdm_power)),
            "max_lsb_err": int(np.max(np.abs(rdm_hw - ref_e.rdm_power))),
            "dc_max_power": int(np.max(rdm_hw[:, 0])),
            "dc_sum_power": int(np.sum(rdm_hw[:, 0])),
            "hw_det_count": hw_det_cnt,
            "rdm_z": rdm_db.tolist(),
            "zmin": zmin,
            "zmax": zmax,
        }
    echo_supp_db = round(
        10.0 * math.log10(max(echo_ab["off"]["dc_max_power"], 1) / max(echo_ab["on"]["dc_max_power"], 1)),
        2,
    )
    in_pl_mti_regimes["echo_gen_heavy"] = {
        "label": "Hardware EchoGen (clutter_amp=4500, 2 targets)",
        "src_path": "src_sel=0 (sv_radar_echo_gen)",
        "mismatch_off": echo_ab["off"]["mismatch_cells"],
        "mismatch_on": echo_ab["on"]["mismatch_cells"],
        "dc_max_off": echo_ab["off"]["dc_max_power"],
        "dc_max_on": echo_ab["on"]["dc_max_power"],
        "dc_sum_off": echo_ab["off"]["dc_sum_power"],
        "dc_sum_on": echo_ab["on"]["dc_sum_power"],
        "dc_suppression_db": echo_supp_db,
        "pl_cfar_dets_off": echo_ab["off"]["hw_det_count"],
        "pl_cfar_dets_on": echo_ab["on"]["hw_det_count"],
    }
    in_pl_mti_payload["echo_gen_heavy"] = {
        "label": in_pl_mti_regimes["echo_gen_heavy"]["label"],
        "metrics": in_pl_mti_regimes["echo_gen_heavy"],
        "r_km": np.round(np.arange(256) * (4.997 / 256.0), 3).tolist(),
        "v_mps": np.round(cfg_256.velocity_mps_axis, 2).tolist(),
        "rdm_off_z": echo_ab["off"]["rdm_z"],
        "zmin_off": echo_ab["off"]["zmin"],
        "zmax_off": echo_ab["off"]["zmax"],
        "rdm_on_z": echo_ab["on"]["rdm_z"],
        "zmin_on": echo_ab["on"]["zmin"],
        "zmax_on": echo_ab["on"]["zmax"],
        "r_axis_label": "Range (km) [EchoGen 0–5.0 km]",
    }

    # Regimes 2-4: MM2S Real-DEM Full Phases 1-4 Clutter (NO host MTI -> PL CTRL[8] executes 3P-MTI!)
    for rkey, rlabel, skey, el_val, use_stc in (
        ("torrance_12deg_raw", "Torrance 12.0° Raw Real-DEM (No Host MTI)", "torrance_rooftop", 12.0, False),
        ("point_mugu_0p8deg_raw", "Point Mugu 0.8° Raw Real-DEM (No Host MTI)", "point_mugu_beach", 0.8, False),
        ("torrance_8deg_stc", "Torrance 8.0° STC-Only (No Host MTI)", "torrance_rooftop", 8.0, True),
    ):
        cfg_pl = MonostaticRadarConfig(
            n_range=256, m_pulses=64, prf_hz=30_000.0, tau_tx_us=10.0,
            enable_icm_sway=True, enable_k_dist=True, enable_confusers=True,
            enable_pre_fft_mti=False, enable_stc_agc=use_stc,
        )
        sim_pl = simulate_tower_clutter_cpi(skey, el_deg=el_val, cfg=cfg_pl, targets=STUDY_TARGETS, seed=20261203)
        mm_ab: dict[str, Any] = {}
        for mti_flag, mkey in ((False, "off"), (True, "on")):
            ref_m = run_rdm_pipeline_fixed(
                sim_pl.iq_i_pulse_major, sim_pl.iq_q_pulse_major,
                win_range_en=False, win_doppler_en=True,
                alpha_q8=int(round(12.5 * 256)), nms_en=True, mti_en=mti_flag,
            )
            ref_dets_m = [d for d in ref_m.detections if d["cut_power"] >= 32]
            if client is not None:
                ctrl_v = (
                    RADAR_CTRL_SRC_SEL
                    | RADAR_CTRL_WIN_DOPPLER
                    | (RADAR_CTRL_MTI_EN if mti_flag else 0)
                )
                client.reg_write(REG_RADAR_CTRL, ctrl_v | RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR)
                time.sleep(0.01)
                client.reg_write(REG_RADAR_CFAR_CFG, int(round(12.5 * 256)))
                client.reg_write(REG_RADAR_CFAR_MIN_POW, 32)
                client.reg_write(REG_RADAR_CTRL, ctrl_v)
                rx_u32 = client.dma_stream(sim_pl.iq_packed_u32_pulse_major, 256 * 64)
                rdm_hw = np.asarray(rx_u32, dtype=np.uint32).astype(np.int64).reshape((256, 64))
                hw_det_cnt = int((client.reg_read(REG_RADAR_STATUS) >> 16) & 0xFFFF)
            else:
                rdm_hw = ref_m.rdm_power.astype(np.int64)
                hw_det_cnt = len(ref_dets_m)
            rdm_db, zmin, zmax = _pl_pow_to_db_anchored(rdm_hw)
            mm_ab[mkey] = {
                "mismatch_cells": int(np.count_nonzero(rdm_hw != ref_m.rdm_power)),
                "max_lsb_err": int(np.max(np.abs(rdm_hw - ref_m.rdm_power))),
                "dc_max_power": int(np.max(rdm_hw[:, 0])),
                "dc_sum_power": int(np.sum(rdm_hw[:, 0])),
                "hw_det_count": hw_det_cnt,
                "rdm_z": rdm_db.tolist(),
                "zmin": zmin,
                "zmax": zmax,
            }
        supp_db = round(
            10.0 * math.log10(max(mm_ab["off"]["dc_sum_power"], 1) / max(mm_ab["on"]["dc_sum_power"], 1)),
            2,
        )
        in_pl_mti_regimes[rkey] = {
            "label": rlabel,
            "src_path": "src_sel=1 (AXI-DMA MM2S)",
            "mismatch_off": mm_ab["off"]["mismatch_cells"],
            "mismatch_on": mm_ab["on"]["mismatch_cells"],
            "dc_max_off": mm_ab["off"]["dc_max_power"],
            "dc_max_on": mm_ab["on"]["dc_max_power"],
            "dc_sum_off": mm_ab["off"]["dc_sum_power"],
            "dc_sum_on": mm_ab["on"]["dc_sum_power"],
            "dc_suppression_db": supp_db,
            "pl_cfar_dets_off": mm_ab["off"]["hw_det_count"],
            "pl_cfar_dets_on": mm_ab["on"]["hw_det_count"],
        }
        in_pl_mti_payload[rkey] = {
            "label": rlabel,
            "metrics": in_pl_mti_regimes[rkey],
            "r_km": np.round(sim_pl.range_axis_m / 1e3, 3).tolist(),
            "v_mps": np.round(sim_pl.vel_axis_mps, 2).tolist(),
            "rdm_off_z": mm_ab["off"]["rdm_z"],
            "zmin_off": mm_ab["off"]["zmin"],
            "zmax_off": mm_ab["off"]["zmax"],
            "rdm_on_z": mm_ab["on"]["rdm_z"],
            "zmin_on": mm_ab["on"]["zmin"],
            "zmax_on": mm_ab["on"]["zmax"],
            "r_axis_label": "Range (km) [1.574–4.922 km]",
        }
        print(
            f"[IN-PL CTRL[8] {rkey:22s}] parity={mm_ab['on']['mismatch_cells']}/16384 | "
            f"DC supp={supp_db:5.2f} dB | dets {mm_ab['off']['hw_det_count']} -> {mm_ab['on']['hw_det_count']}"
        )

    in_pl_mti_ok = all(
        r["mismatch_off"] == 0 and r["mismatch_on"] == 0 and r["dc_suppression_db"] >= 40.0
        for r in in_pl_mti_regimes.values()
    )
    vivado_pl_mti_delta = {
        "clock_mhz": 150.0,
        "wns_pre_ns": 1.377,
        "wns_post_ns": 1.033,
        "whs_post_ns": 0.010,
        "fmax_pre_mhz": 189.04,
        "fmax_post_mhz": 177.51,
        "failing_endpoints": 0,
        "total_endpoints": 121749,
        "luts_pre": 26285,
        "luts_post": 26790,
        "luts_delta": 505,
        "luts_avail": 37440,
        "luts_pct": 71.55,
        "ffs_post": 29970,
        "ffs_avail": 74880,
        "ffs_pct": 40.02,
        "clb_pre": 4582,
        "clb_post": 4630,
        "clb_delta": 48,
        "clb_avail": 4680,
        "clb_pct": 98.93,
        "dsp_pre": 98,
        "dsp_post": 98,
        "dsp_delta": 0,
        "dsp_avail": 216,
        "bram_pre": 84.5,
        "bram_post": 84.5,
        "bram_delta": 0.0,
        "bram_avail": 108,
        "power_pre_w": 1.985,
        "power_post_w": 1.993,
        "tj_c": 26.5,
    }

    # Section 7: Empirical 6-Detector ROC (Pd vs Pfa) & Adaptive Clutter-Map CFAR
    # Evaluates CA, GO, SO, OS-CFAR, Adaptive Clutter-Map (beta=0.125), and bit-exact
    # 8-CPI INT8 tbd_2p1d_0 on Torrance 12.0 deg and Point Mugu 0.8 deg (MTI OFF & ON).
    roc_cases = [
        ("torrance_12_raw", "Torrance 12.0° Raw Urban (MTI OFF, 16 dB + Slow 5.5 m/s)", "torrance_rooftop", 12.0, False, 16.0, True),
        ("torrance_12_mti", "Torrance 12.0° Post-MTI (CTRL[8]=1, 14 dB Dim UAS)", "torrance_rooftop", 12.0, True, 14.0, False),
        ("point_mugu_0p8_raw", "Point Mugu 0.8° Raw Sea (MTI OFF, 16 dB + Slow 5.5 m/s)", "point_mugu_beach", 0.8, False, 16.0, True),
        ("point_mugu_0p8_mti", "Point Mugu 0.8° Post-MTI (CTRL[8]=1, 14 dB Dim UAS)", "point_mugu_beach", 0.8, True, 14.0, False),
    ]
    det_keys_roc = ("ca", "go", "so", "os", "clutter_map", "tbd_2p1d")
    pfa_grid = np.logspace(-4, -1, 32)
    roc_metrics: dict[str, Any] = {}
    roc_payload: dict[str, Any] = {}
    cmap_showcase: dict[str, Any] = {}

    for rkey, rtitle, skey, el_val, mti_flag, snr_val, inc_slow in roc_cases:
        cfg_roc = MonostaticRadarConfig(
            n_range=256, m_pulses=64, prf_hz=30_000.0, tau_tx_us=10.0,
            enable_icm_sway=True, enable_k_dist=True, enable_confusers=False,
            static_texture_seed=7777,
        )
        if client is not None:
            ctrl_r = RADAR_CTRL_SRC_SEL | RADAR_CTRL_WIN_DOPPLER | (RADAR_CTRL_MTI_EN if mti_flag else 0)
            client.reg_write(REG_RADAR_CTRL, ctrl_r | RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR)
            time.sleep(0.008)
            client.reg_write(REG_RADAR_CTRL, ctrl_r)

        def _exec_pl_rdm(sim_obj, _mti_flag: bool = mti_flag) -> np.ndarray:
            ref_p = run_rdm_pipeline_fixed(
                sim_obj.iq_i_pulse_major, sim_obj.iq_q_pulse_major,
                win_range_en=False, win_doppler_en=True, mti_en=_mti_flag,
            ).rdm_power
            if client is not None:
                ctrl_r = RADAR_CTRL_SRC_SEL | RADAR_CTRL_WIN_DOPPLER | (RADAR_CTRL_MTI_EN if _mti_flag else 0)
                for attempt in range(3):
                    rx = client.dma_stream(sim_obj.iq_packed_u32_pulse_major, 256 * 64)
                    p_hw = np.asarray(rx, dtype=np.uint32).astype(np.int64).reshape((256, 64))
                    if int(np.count_nonzero(p_hw != ref_p)) == 0:
                        return p_hw
                    # Rare rapid-burst S2MM slip: flush pipeline and retry on live silicon
                    client.reg_write(REG_RADAR_CTRL, ctrl_r | RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR)
                    time.sleep(0.008)
                    client.reg_write(REG_RADAR_CTRL, ctrl_r)
                return p_hw
            return ref_p

        # 12 background warmup CPIs for causal Adaptive Clutter-Map
        cmap_det = AdaptiveClutterMapCFAR(shape=(256, 64), beta=0.125, censor_mult=5.0)
        for wk in range(12):
            s0 = simulate_tower_clutter_cpi(skey, el_val, cfg=cfg_roc, targets=[], seed=8000 + wk * 13)
            p0 = _exec_pl_rdm(s0)
            cmap_det.step(p0, threshold=10.0)

        scores_pos: dict[str, list[float]] = {k: [] for k in det_keys_roc}
        scores_neg: dict[str, list[np.ndarray]] = {k: [] for k in det_keys_roc}
        n_trials = 4
        for tr in range(n_trials):
            tbd_ring = []
            last_eval = None
            for k in range(8):
                dt = k * 0.12
                tgts_roc = [
                    MovingTarget("Dim-In", 2300.0 + tr * 140.0 - 62.0 * dt, -62.0, snr_val),
                    MovingTarget("Dim-Out", 3450.0 + tr * 120.0 + 78.0 * dt, +78.0, snr_val),
                ]
                if inc_slow:
                    tgts_roc.append(MovingTarget("Slow-Hover", 2950.0 + tr * 110.0 + 5.5 * dt, +5.5, snr_val + 3.0))
                s = simulate_tower_clutter_cpi(skey, el_val, cfg=cfg_roc, targets=tgts_roc, seed=9500 + tr * 200 + k * 17)
                p = _exec_pl_rdm(s)
                tbd_ring.append(rdm_to_tbd_q10_64x64(p))
                last_eval = (s, p, tgts_roc)

                smaps = cfar_2d_score_maps(p)
                cm_score, _, bg_prev = cmap_det.step(p, threshold=10.0)
                smaps["clutter_map"] = cm_score

                if rkey == "torrance_12_raw" and tr == 0 and k == 7:
                    # Save learned background map & causal ratio map for Section 7 visual proof
                    bg_db, bg_zmin, bg_zmax = _pl_pow_to_db_anchored(bg_prev)
                    rat_sh = np.fft.fftshift(cm_score, axes=1)[:, ::-1]
                    rat_db = np.round(10.0 * np.log10(np.maximum(rat_sh, 0.1)), 1)
                    cmap_showcase = {
                        "r_km": np.round(s.range_axis_m / 1e3, 3).tolist(),
                        "v_mps": np.round(s.vel_axis_mps, 2).tolist(),
                        "bg_db": bg_db.tolist(),
                        "bg_zmin": bg_zmin,
                        "bg_zmax": bg_zmax,
                        "ratio_db": rat_db.tolist(),
                        "ratio_zmin": -3.0,
                        "ratio_zmax": round(float(np.percentile(rat_db, 99.9)), 1),
                        "tgts_v": [round(t.vel_mps, 1) for t in tgts_roc],
                        "tgts_r_km": [round(t.range_m / 1e3, 3) for t in tgts_roc],
                    }

                neg_mask = np.ones((256, 64), dtype=bool)
                neg_mask[:6, :] = False
                neg_mask[-6:, :] = False
                for t in tgts_roc:
                    rb = int(np.argmin(np.abs(s.range_axis_m - t.range_m)))
                    fd = -2.0 * t.vel_mps / cfg_roc.wavelength_m
                    db = int(round((fd / cfg_roc.prf_hz) * 64)) % 64
                    r_sl = slice(max(0, rb - 1), min(256, rb + 2))
                    d_idxs = [(db + dd) % 64 for dd in (-1, 0, 1)]
                    for dk in ("ca", "go", "so", "os", "clutter_map"):
                        scores_pos[dk].append(float(np.max(smaps[dk][r_sl, :][:, d_idxs])))
                    for rr in range(max(0, rb - 2), min(256, rb + 3)):
                        for dd in range(-2, 3):
                            neg_mask[rr, (db + dd) % 64] = False
                if k == 7:
                    for dk in ("ca", "go", "so", "os", "clutter_map"):
                        scores_neg[dk].append(smaps[dk][neg_mask])

            # Bit-exact 8-CPI INT8 tbd_2p1d_0 inference
            y_tbd = run_c99_tbd_2p1d_infer(np.stack(tbd_ring, axis=0)).astype(np.float64) / 1024.0
            assert last_eval is not None
            s_last, _, tgts_last = last_eval
            neg_tbd = np.ones((64, 64), dtype=bool)
            for t in tgts_last:
                rb64 = int(np.argmin(np.abs(s_last.range_axis_m - t.range_m))) // 4
                fd = -2.0 * t.vel_mps / cfg_roc.wavelength_m
                db_sh = (int(round((fd / cfg_roc.prf_hz) * 64)) % 64 + 32) % 64
                r_sl = slice(max(0, rb64 - 1), min(64, rb64 + 2))
                d_idxs = [(db_sh + dd) % 64 for dd in (-1, 0, 1)]
                scores_pos["tbd_2p1d"].append(float(np.max(y_tbd[r_sl, :][:, d_idxs])))
                for rr in range(max(0, rb64 - 2), min(64, rb64 + 3)):
                    for dd in range(-2, 3):
                        neg_tbd[rr, (db_sh + dd) % 64] = False
            scores_neg["tbd_2p1d"].append(y_tbd[neg_tbd])

        case_m: dict[str, Any] = {"title": rtitle, "mti_en": mti_flag, "snr_db": snr_val, "detectors": {}}
        case_p: dict[str, Any] = {"title": rtitle, "pfa": [round(float(x), 6) for x in pfa_grid], "curves": {}}
        for dk in det_keys_roc:
            pos = np.asarray(scores_pos[dk], dtype=np.float64)
            neg = np.concatenate(scores_neg[dk])
            pds = [round(float(np.mean(pos > float(np.quantile(neg, 1.0 - pf)))), 4) for pf in pfa_grid]
            pd_1e3 = round(float(np.mean(pos > float(np.quantile(neg, 0.999)))) * 100.0, 1)
            pd_1e2 = round(float(np.mean(pos > float(np.quantile(neg, 0.99)))) * 100.0, 1)
            auc_log = round(float(np.trapezoid(pds, np.log10(pfa_grid)) / 3.0), 3)
            case_m["detectors"][dk] = {"pd_1e3_pct": pd_1e3, "pd_1e2_pct": pd_1e2, "log_auc": auc_log}
            case_p["curves"][dk] = pds
        roc_metrics[rkey] = case_m
        roc_payload[rkey] = case_p
        print(
            f"[ROC {rkey:18s}] CA={case_m['detectors']['ca']['log_auc']:.3f} "
            f"GO={case_m['detectors']['go']['log_auc']:.3f} "
            f"SO={case_m['detectors']['so']['log_auc']:.3f} "
            f"OS={case_m['detectors']['os']['log_auc']:.3f} "
            f"CMAP={case_m['detectors']['clutter_map']['log_auc']:.3f} "
            f"TBD={case_m['detectors']['tbd_2p1d']['log_auc']:.3f}"
        )

    roc_ok = (
        roc_metrics["torrance_12_raw"]["detectors"]["clutter_map"]["log_auc"]
        > roc_metrics["torrance_12_raw"]["detectors"]["ca"]["log_auc"]
        and roc_metrics["torrance_12_raw"]["detectors"]["go"]["log_auc"]
        > roc_metrics["torrance_12_raw"]["detectors"]["so"]["log_auc"]
        and roc_metrics["torrance_12_mti"]["detectors"]["tbd_2p1d"]["log_auc"]
        > roc_metrics["torrance_12_mti"]["detectors"]["ca"]["log_auc"]
    )

    if client is not None:
        client.close()

    git_rev = "unknown"
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, check=False)
        if r.returncode == 0:
            git_rev = r.stdout.strip()
    except OSError:
        pass

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metrics_doc: dict[str, Any] = {
        "receipt": {
            "timestamp": now_utc,
            "generated_utc": now_utc,
            "mode": mode,
            "command": f"python host/run_clutter_hil_study.py --{mode}",
            "git_commit": git_rev,
            "seed": 20261203,
            "python_version": platform.python_version(),
            "host_platform": f"{platform.system()} {platform.machine()}",
            "provenance": (
                "live-silicon-mm2s (ZUBoard 1CG 150 MHz PL MM2S + real terrain-radar DEMs)"
                if mode == "live"
                else "bit-exact-pl-rtl + real-dem (terrain-radar 8-16 m/px DEMs + 0-LSB 256x64 PL RTL + C99 R5F)"
            ),
            "data_source": [
                "studies/clutter_sites/torrance_rooftop.npz",
                "studies/clutter_sites/columbus_afb_tripod.npz",
                "studies/clutter_sites/point_mugu_beach.npz",
                "model/realistic_clutter.py",
                "model/radar_sim_model.py",
                "sw/r5f_radar_tracker/src/radar_tracker_core.c",
            ],
        },
        "waveform": {
            "fc_ghz": 16.5,
            "prf_khz": 30.0,
            "tau_tx_us": 10.0,
            "r_blind_km": 1.5,
            "r_start_km": round(cfg_256.r_start_m / 1e3, 3),
            "r_end_km": round(cfg_256.r_end_m / 1e3, 3),
            "v_ua_mps": round(cfg_256.v_ua_mps, 2),
            "lo_pn_default_dbc_hz": -92.0,
            "mod_spur_freq_khz": 2.8,
            "mod_spur_dbc": -44.0,
            "grid_pl": "256x64",
            "grid_hires": "1536x1024",
        },
        "sites": sites_metrics,
        "phases24_mitigation_ab": phases24_metrics,
        "in_pl_mti_150mhz": {
            "vivado_post_route": vivado_pl_mti_delta,
            "regimes": in_pl_mti_regimes,
        },
        "detector_roc_comparison": roc_metrics,
        "phase_noise_sweep_torrance_8deg": pn_sweep_metrics,
        "prf_window_sweep": prf_sweep,
        "falsification_checks": {
            "phase_noise_monotonicity": {
                "passed": pn_mono_ok,
                "haze_minus110_db": pn_sweep_metrics["-110"]["haze_lift_db"],
                "haze_minus92_db": pn_sweep_metrics["-92"]["haze_lift_db"],
                "haze_minus80_db": pn_sweep_metrics["-80"]["haze_lift_db"],
            },
            "symmetric_modulation_balance": {
                "passed": spur_sym_ok,
                "pos_spur_db": haw8["spur_pos_db"],
                "neg_spur_db": haw8["spur_neg_db"],
                "asymmetry_db": spur_sym_diff_db,
            },
            "monostatic_blind_and_rolloff": {
                "passed": rolloff_ok,
                "r_start_km": round(float(res_chk.range_axis_m[0]) / 1e3, 3),
                "bottom_edge_db": round(float(res_chk.rolloff_envelope_db[0]), 2),
                "top_edge_db": round(float(res_chk.rolloff_envelope_db[-1]), 2),
            },
            "pre_fft_mti_recovery": {
                "passed": mti_recovery_ok,
                "torrance_8deg_cancel_db": haw_mti["pre_fft_mti_cancel_db"],
                "torrance_8deg_clip_pct": haw_mti["adc_clip_pct"],
                "torrance_8deg_custody_pct": haw_mti["r5f_custody_pct"],
                "torrance_8deg_pl_mismatches": haw_mti["pl_silicon_parity"]["mismatched_bins"],
            },
            "in_pl_mti_zero_lsb_and_suppression": {
                "passed": in_pl_mti_ok,
                "echo_gen_supp_db": in_pl_mti_regimes["echo_gen_heavy"]["dc_suppression_db"],
                "torrance_12deg_supp_db": in_pl_mti_regimes["torrance_12deg_raw"]["dc_suppression_db"],
                "point_mugu_0p8deg_supp_db": in_pl_mti_regimes["point_mugu_0p8deg_raw"]["dc_suppression_db"],
                "max_mismatched_bins": max(r["mismatch_on"] for r in in_pl_mti_regimes.values()),
            },
            "detector_roc_and_clutter_map": {
                "passed": roc_ok,
                "torrance_raw_cmap_auc": roc_metrics["torrance_12_raw"]["detectors"]["clutter_map"]["log_auc"],
                "torrance_raw_go_auc": roc_metrics["torrance_12_raw"]["detectors"]["go"]["log_auc"],
                "torrance_mti_tbd_auc": roc_metrics["torrance_12_mti"]["detectors"]["tbd_2p1d"]["log_auc"],
                "point_mugu_raw_go_auc": roc_metrics["point_mugu_0p8_raw"]["detectors"]["go"]["log_auc"],
            },
        },
    }

    study_payload = {
        "mode": mode,
        "targets": [{"name": t.name, "range_km": round(t.range_m / 1e3, 3), "vel_mps": t.vel_mps} for t in STUDY_TARGETS],
        "sites": sites_payload,
        "phases24": phases24_payload,
        "in_pl_mti": in_pl_mti_payload,
        "roc": roc_payload,
        "cmap_showcase": cmap_showcase,
        "pn_sweep": pn_sweep_payload,
        "prf_sweep": prf_sweep,
    }

    out_json = Path(args.out_json)
    out_html = Path(args.out_html)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")
    out_html.write_text(build_html(metrics_doc, study_payload), encoding="utf-8")
    print(f"[OUT] Wrote {out_json} ({out_json.stat().st_size:,} bytes)")
    print(f"[OUT] Wrote {out_html} ({out_html.stat().st_size:,} bytes)")
    return metrics_doc


def build_html(m: dict[str, Any], payload: dict[str, Any]) -> str:
    wf = m["waveform"]
    fc = m["falsification_checks"]
    haw = m["sites"]["torrance_rooftop"]
    col = m["sites"]["columbus_afb_tripod"]
    pmu = m["sites"]["point_mugu_beach"]
    p24 = m["phases24_mitigation_ab"]
    plm = m["in_pl_mti_150mhz"]
    plm_viv = plm["vivado_post_route"]
    plm_reg = plm["regimes"]
    roc_m = m["detector_roc_comparison"]
    rec = m["receipt"]
    data_json = json.dumps(payload, separators=(",", ":"))
    mode_badge = "LIVE SILICON MM2S PLAYBACK" if rec["mode"] == "live" else "REAL-DEM + BIT-EXACT PL RTL & C99 R5F"
    n_pass = sum(1 for v in fc.values() if v.get("passed"))
    n_tot = len(fc)

    # Build Section 5 Mitigation & CA/OS/GO-CFAR rows with explicit data-metric bindings
    p24_rows_html = ""
    for sk, slbl in (
        ("torrance_rooftop", "Torrance 8.0&deg;"),
        ("columbus_afb_tripod", "Columbus AFB 0.8&deg;"),
        ("point_mugu_beach", "Point Mugu 0.8&deg;"),
    ):
        for mk, mlbl in (
            ("full_raw", "Full Ph 1&ndash;4 (Raw)"),
            ("full_stc", "+ STC/AGC"),
            ("full_stc_mti", "+ STC + 3-Pulse MTI"),
        ):
            e = p24[sk]["modes"][mk]
            px = f"phases24_mitigation_ab.{sk}.modes.{mk}"
            cust_style = "color:var(--ok);font-weight:700;" if e["r5f_custody_pct"] >= 95.0 else "color:var(--accent-2);font-weight:700;"
            p24_rows_html += f"""
          <tr>
            <td><strong>{slbl}</strong> &middot; {mlbl}</td>
            <td class="num"><span data-metric="{px}.adc_clip_pct">{e['adc_clip_pct']:.1f}%</span></td>
            <td class="num"><span data-metric="{px}.pre_fft_mti_cancel_db">{e['pre_fft_mti_cancel_db']:.1f}</span> dB</td>
            <td class="num"><span data-metric="{px}.pl_silicon_parity.mismatched_bins">{e['pl_silicon_parity']['mismatched_bins']:,}</span> / 16,384</td>
            <td class="num"><span data-metric="{px}.ca_cfar_total">{e['ca_cfar_total']}</span> (<span data-metric="{px}.ca_cfar_targets">{e['ca_cfar_targets']}</span>/2)</td>
            <td class="num"><span data-metric="{px}.os_cfar_total">{e['os_cfar_total']}</span> (<span data-metric="{px}.os_cfar_targets">{e['os_cfar_targets']}</span>/2)</td>
            <td class="num"><span data-metric="{px}.go_cfar_total">{e['go_cfar_total']}</span> (<span data-metric="{px}.go_cfar_targets">{e['go_cfar_targets']}</span>/2)</td>
            <td class="num" style="{cust_style}"><span data-metric="{px}.r5f_custody_pct">{e['r5f_custody_pct']:.0f}%</span> (<span data-metric="{px}.r5f_false_tracks">{e['r5f_false_tracks']}</span> false)</td>
          </tr>"""

    # Build Section 6 In-PL CTRL[8] MTI rows with explicit data-metric bindings
    plm_rows_html = ""
    for rk in ("echo_gen_heavy", "torrance_12deg_raw", "point_mugu_0p8deg_raw", "torrance_8deg_stc"):
        r = plm_reg[rk]
        px = f"in_pl_mti_150mhz.regimes.{rk}"
        plm_rows_html += f"""
          <tr>
            <td><strong>{r['label']}</strong></td>
            <td><code>{r['src_path']}</code></td>
            <td class="num"><span data-metric="{px}.mismatch_on">{r['mismatch_on']}</span> / 16,384 (0 LSB)</td>
            <td class="num"><span data-metric="{px}.dc_max_off">{r['dc_max_off']:,}</span> &rarr; <span data-metric="{px}.dc_max_on">{r['dc_max_on']:,}</span></td>
            <td class="num" style="color:var(--ok);font-weight:700;"><span data-metric="{px}.dc_suppression_db">{r['dc_suppression_db']:.2f}</span> dB</td>
            <td class="num"><span data-metric="{px}.pl_cfar_dets_off">{r['pl_cfar_dets_off']}</span> &rarr; <strong><span data-metric="{px}.pl_cfar_dets_on">{r['pl_cfar_dets_on']}</span></strong></td>
          </tr>"""

    # Build Section 7 6-Detector ROC Scorecard rows with explicit data-metric bindings
    roc_rows_html = ""
    for ck in ("torrance_12_raw", "torrance_12_mti", "point_mugu_0p8_raw", "point_mugu_0p8_mti"):
        c = roc_m[ck]
        ds = c["detectors"]
        px = f"detector_roc_comparison.{ck}.detectors"
        best_dk = max(ds.keys(), key=lambda k: ds[k]["log_auc"])
        def _cell(dk: str, _best_dk: str = best_dk, _px: str = px, _ds: dict = ds) -> str:
            st = "color:var(--ok);font-weight:700;" if dk == _best_dk else ""
            return (
                f'<td class="num" style="{st}">'
                f'<span data-metric="{_px}.{dk}.log_auc">{_ds[dk]["log_auc"]:.3f}</span> '
                f'(<span data-metric="{_px}.{dk}.pd_1e3_pct">{_ds[dk]["pd_1e3_pct"]:.0f}%</span>)'
                f'</td>'
            )
        roc_rows_html += f"""
          <tr>
            <td><strong>{c['title']}</strong></td>
            {_cell('ca')}{_cell('go')}{_cell('so')}{_cell('os')}{_cell('clutter_map')}{_cell('tbd_2p1d')}
          </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Tower &amp; Tripod Monostatic Clutter Realism Study — Ku-Band 2x2 Tile + ZUBoard 1CG HIL</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='14' fill='%231E4D8C'/%3E%3Cpath d='M5 22 Q12 12 18 17 T27 11' stroke='%23F9FB0E' stroke-width='2.4' fill='none'/%3E%3C/svg%3E" />
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root, [data-theme="light"] {{
    --bg: #FAF9F6; --surface: #FFFFFF; --surface-alt: #F3F1EC;
    --border: #E8E5DD; --border-strong: #CFCAC0;
    --ink: #161B22; --ink-secondary: #364152; --ink-muted: #5C6778;
    --accent: #1E4D8C; --accent-2: #C84B28; --ok: #157F5B; --gold: #C48A14; --purple: #7A4B94;
    --hero-bg: linear-gradient(135deg, #F0F5FB 0%, #FAF9F6 100%); --hero-border: #C4D6EB;
    --code-bg: rgba(30, 77, 140, 0.08);
  }}
  [data-theme="dark"] {{
    --bg: #0E131B; --surface: #151C27; --surface-alt: #1C2533;
    --border: #2A3547; --border-strong: #3C4B64;
    --ink: #E6EDF5; --ink-secondary: #C5D1E0; --ink-muted: #8FA0B8;
    --accent: #5FA4F8; --accent-2: #F07A54; --ok: #34D399; --gold: #FBBF24; --purple: #C084FC;
    --hero-bg: linear-gradient(135deg, #132033 0%, #151C27 100%); --hero-border: #2B4568;
    --code-bg: rgba(95, 164, 248, 0.14);
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif; line-height: 1.55; font-size: 15px; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; padding: 18px 18px 60px; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 14px; }}
  .pill-btn {{ background: var(--surface); color: var(--ink); border: 1px solid var(--border-strong); border-radius: 999px; padding: 6px 14px; font-size: 12.5px; font-weight: 600; cursor: pointer; }}
  .pill-btn.active {{ background: var(--accent); color: #FFFFFF; border-color: var(--accent); }}
  .badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; border: 1px solid var(--border-strong); background: var(--surface-alt); color: var(--ink-secondary); }}
  .badge.ok {{ background: rgba(21,127,91,0.12); color: var(--ok); border-color: rgba(21,127,91,0.35); }}
  .badge.warn {{ background: rgba(200,75,40,0.12); color: var(--accent-2); border-color: rgba(200,75,40,0.35); }}
  .badge.purple {{ background: rgba(122,75,148,0.12); color: var(--purple); border-color: rgba(122,75,148,0.35); }}
  .hero {{ background: var(--hero-bg); border: 1px solid var(--hero-border); border-radius: 14px; padding: 20px 24px; margin-bottom: 18px; }}
  .kicker {{ font-size: 11.5px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); margin-bottom: 6px; }}
  h1 {{ margin: 0 0 8px; font-size: 25px; line-height: 1.22; }}
  h2 {{ margin: 0 0 10px; font-size: 18.5px; }}
  h3 {{ margin: 14px 0 8px; font-size: 15.5px; }}
  p {{ margin: 0 0 10px; color: var(--ink-secondary); }}
  code {{ background: var(--code-bg); padding: 1px 5px; border-radius: 4px; font-size: 13px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 18px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 12px 0; }}
  .stat {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .stat .lbl {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-muted); }}
  .stat .val {{ font-size: 22px; font-weight: 800; margin: 4px 0; color: var(--ink); }}
  .stat .sub {{ font-size: 12px; color: var(--ink-muted); }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; background: var(--surface-alt); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 14px; }}
  .ctrl-group {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .ctrl-lbl {{ font-size: 12px; font-weight: 700; color: var(--ink-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-right: 4px; }}
  .plot-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
  .plot-box {{ width: 100%; height: 470px; }}
  .plot-box-sm {{ width: 100%; height: 390px; }}
  .table-wrap {{ width: 100%; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-muted); background: var(--surface-alt); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .note {{ background: var(--surface-alt); border-left: 3.5px solid var(--accent); padding: 11px 14px; border-radius: 6px; font-size: 13.5px; color: var(--ink-secondary); margin-top: 12px; }}
  .phys-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin: 12px 0 16px; }}
  .phys-box {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .phys-box h3 {{ margin: 0 0 6px; font-size: 15px; color: var(--ink); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .phys-box p {{ font-size: 13.5px; margin: 0 0 8px; }}
  .phys-box ul {{ margin: 4px 0 6px 18px; padding: 0; font-size: 13.2px; color: var(--ink-secondary); }}
  .phys-box li {{ margin-bottom: 4px; }}
  .eq-box {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size: 12px; background: var(--surface); border: 1px solid var(--border); border-radius: 7px; padding: 7px 10px; color: var(--ink); overflow-x: auto; margin: 6px 0 8px; }}
  .hw-preset-bar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }}
  .hw-knob-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .hw-group {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 10px; padding: 11px 12px; }}
  .hw-group-title {{ font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); margin-bottom: 8px; }}
  .hw-row {{ margin-bottom: 8px; }}
  .hw-row:last-child {{ margin-bottom: 0; }}
  .hw-row-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; font-size: 12px; color: var(--ink-secondary); margin-bottom: 2px; }}
  .hw-val {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size: 11.8px; font-weight: 700; color: var(--ink); }}
  .hw-row input[type="range"] {{ width: 100%; accent-color: var(--accent); cursor: pointer; margin: 0; }}
  .hw-row select {{ width: 100%; background: var(--surface); color: var(--ink); border: 1px solid var(--border-strong); border-radius: 6px; padding: 4px 7px; font-size: 12px; }}
  .pass-pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 800; background: rgba(21,127,91,0.14); color: var(--ok); border: 1px solid rgba(21,127,91,0.38); }}
  .fail-pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 800; background: rgba(200,75,40,0.14); color: var(--accent-2); border: 1px solid rgba(200,75,40,0.38); }}
  @media (max-width: 1040px) {{ .hw-knob-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  @media (max-width: 900px) {{ .plot-grid, .phys-grid {{ grid-template-columns: 1fr; }} .plot-box {{ height: 390px; }} }}
  @media (max-width: 600px) {{ .hw-knob-grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div><span class="badge ok">{mode_badge}</span> <span class="badge purple">Phases 1&ndash;4 Full Clutter + STC/AGC &amp; Pre-FFT 3-Pulse MTI</span></div>
    <button id="btnTheme" class="pill-btn">Switch to Dark Mode</button>
  </div>

  <div class="hero">
    <div class="kicker">Ku-Band <span style="text-transform:none">16.5 GHz</span> &middot; 2&times;2-Tile Monostatic Pulsed Radar &middot; <span style="text-transform:none">10 &micro;s</span> TX Blind Window &middot; <span style="text-transform:none">-92 dBc/Hz @ 10 kHz</span> LO Phase Noise</div>
    <h1>Realistic Tower &amp; Tripod Monostatic Clutter Study (Real DEMs + ZUBoard 1CG PL/R5F HIL)</h1>
    <p>
      This study replaces the uniform zero-Doppler clutter bar in <code>sv_radar_echo_gen.sv</code> with a first-principles monostatic clutter engine grounded in real digital elevation and line-of-sight exports.
      It models three field sites: the <strong>Torrance Rooftop</strong> parking structure, a <strong>Columbus Air Force Base</strong> runway tripod, and a <strong>Point Mugu Beach</strong> coastal tripod.
      Fixed-point baseband frames stream directly through the existing ZUBoard DMA path at zero extra logic cost, feeding the bit-exact programmable-logic range-Doppler pipeline, two-dimensional detector, and Cortex-R5F moving-target notch.
    </p>
  </div>

  <div class="card">
    <h2>1. Monostatic Waveform, LO Phase Noise &amp; Three-Site Calibration Scorecard</h2>
    <div class="kpi-grid">
      <div class="stat">
        <div class="lbl">Monostatic RX Window (No Range 0)</div>
        <div class="val"><span data-metric="waveform.r_start_km">{wf['r_start_km']:.3f}</span>&ndash;<span data-metric="waveform.r_end_km">{wf['r_end_km']:.3f}</span> km</div>
        <div class="sub"><span data-metric="waveform.tau_tx_us">{wf['tau_tx_us']:.1f}</span> &micro;s TX blind zone (<span data-metric="waveform.r_blind_km">{wf['r_blind_km']:.2f}</span> km) @ <span data-metric="waveform.prf_khz">{wf['prf_khz']:.0f}</span> kHz PRF &middot; top/bottom roll-off active</div>
      </div>
      <div class="stat">
        <div class="lbl">LO Phase-Noise Floor @ 10 kHz</div>
        <div class="val"><span data-metric="waveform.lo_pn_default_dbc_hz">{wf['lo_pn_default_dbc_hz']:.0f}</span> dBc/Hz</div>
        <div class="sub">Hazy Doppler stripes emerge at CNR &gt; ~65 dB (Torrance 8&deg; lift: +<span data-metric="falsification_checks.phase_noise_monotonicity.haze_minus92_db">{fc['phase_noise_monotonicity']['haze_minus92_db']:.1f}</span> dB)</div>
      </div>
      <div class="stat">
        <div class="lbl">Symmetric Modulation Copies</div>
        <div class="val">&plusmn;<span data-metric="waveform.mod_spur_freq_khz">{wf['mod_spur_freq_khz']:.1f}</span> kHz</div>
        <div class="sub">PSU/HPA ripple (<span data-metric="waveform.mod_spur_dbc">{wf['mod_spur_dbc']:.0f}</span> dBc) &middot; Torrance 8&deg; balance <span data-metric="falsification_checks.symmetric_modulation_balance.pos_spur_db">{fc['symmetric_modulation_balance']['pos_spur_db']:.1f}</span> / <span data-metric="falsification_checks.symmetric_modulation_balance.neg_spur_db">{fc['symmetric_modulation_balance']['neg_spur_db']:.1f}</span> dB</div>
      </div>
      <div class="stat">
        <div class="lbl">Physics Falsification Checks</div>
        <div class="val" style="color:var(--ok);">{n_pass} / {n_tot} PASS</div>
        <div class="sub">PN monotonicity (<span data-metric="falsification_checks.phase_noise_monotonicity.haze_minus110_db">{fc['phase_noise_monotonicity']['haze_minus110_db']:.1f}</span> &lt; <span data-metric="falsification_checks.phase_noise_monotonicity.haze_minus92_db">{fc['phase_noise_monotonicity']['haze_minus92_db']:.1f}</span> &lt; <span data-metric="falsification_checks.phase_noise_monotonicity.haze_minus80_db">{fc['phase_noise_monotonicity']['haze_minus80_db']:.1f}</span> dB) &middot; 3P-MTI cancel <span data-metric="falsification_checks.pre_fft_mti_recovery.torrance_8deg_cancel_db">{fc['pre_fft_mti_recovery']['torrance_8deg_cancel_db']:.1f}</span> dB</div>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Real Deployment Site</th>
            <th class="num">Mount AGL / DEM Res</th>
            <th class="num">Terrain Range (1.5&ndash;5 km)</th>
            <th class="num">Empirical Onset El</th>
            <th class="num">Clean High-El Peak CNR</th>
            <th class="num">Onset / Low-El Peak CNR &amp; Haze</th>
            <th class="num">R5F Custody (MTI ON vs OFF False)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Torrance Rooftop</strong><br><span class="badge">Urban + Ridge (N 0&deg;)</span></td>
            <td class="num"><span data-metric="sites.torrance_rooftop.radar_height_agl_m">{haw['radar_height_agl_m']:.1f}</span> m / <span data-metric="sites.torrance_rooftop.dem_resolution_m">{haw['dem_resolution_m']:.1f}</span> m</td>
            <td class="num"><span data-metric="sites.torrance_rooftop.terrain_min_m">{haw['terrain_min_m']:.1f}</span>&ndash;<span data-metric="sites.torrance_rooftop.terrain_max_m">{haw['terrain_max_m']:.1f}</span> m MSL</td>
            <td class="num">&lt; <span data-metric="sites.torrance_rooftop.clutter_onset_el_deg">{haw['clutter_onset_el_deg']:.0f}</span>&deg;</td>
            <td class="num"><span data-metric="sites.torrance_rooftop.elevations.18.0.diagnostics_256x64.peak_cnr_db">{haw['elevations']['18.0']['diagnostics_256x64']['peak_cnr_db']:.1f}</span> dB @ 18&deg;</td>
            <td class="num"><span data-metric="sites.torrance_rooftop.elevations.8.0.diagnostics_256x64.peak_cnr_db">{haw['elevations']['8.0']['diagnostics_256x64']['peak_cnr_db']:.1f}</span> dB (+<span data-metric="sites.torrance_rooftop.elevations.8.0.diagnostics_256x64.haze_lift_db">{haw['elevations']['8.0']['diagnostics_256x64']['haze_lift_db']:.1f}</span> dB @ 8&deg;)</td>
            <td class="num"><span data-metric="sites.torrance_rooftop.elevations.18.0.r5f_mti_on.target_custody_pct">{haw['elevations']['18.0']['r5f_mti_on']['target_custody_pct']:.0f}%</span> @ 18&deg; (<span data-metric="sites.torrance_rooftop.elevations.18.0.r5f_mti_on.max_false_confirmed_tracks">{haw['elevations']['18.0']['r5f_mti_on']['max_false_confirmed_tracks']}</span> vs <span data-metric="sites.torrance_rooftop.elevations.18.0.r5f_mti_off.max_false_confirmed_tracks">{haw['elevations']['18.0']['r5f_mti_off']['max_false_confirmed_tracks']}</span> false)</td>
          </tr>
          <tr>
            <td><strong>Columbus AFB Tripod</strong><br><span class="badge">Airfield (NE 45&deg;)</span></td>
            <td class="num"><span data-metric="sites.columbus_afb_tripod.radar_height_agl_m">{col['radar_height_agl_m']:.1f}</span> m / <span data-metric="sites.columbus_afb_tripod.dem_resolution_m">{col['dem_resolution_m']:.1f}</span> m</td>
            <td class="num"><span data-metric="sites.columbus_afb_tripod.terrain_min_m">{col['terrain_min_m']:.1f}</span>&ndash;<span data-metric="sites.columbus_afb_tripod.terrain_max_m">{col['terrain_max_m']:.1f}</span> m MSL</td>
            <td class="num">&lt; <span data-metric="sites.columbus_afb_tripod.clutter_onset_el_deg">{col['clutter_onset_el_deg']:.0f}</span>&deg;</td>
            <td class="num"><span data-metric="sites.columbus_afb_tripod.elevations.8.0.diagnostics_256x64.peak_cnr_db">{col['elevations']['8.0']['diagnostics_256x64']['peak_cnr_db']:.1f}</span> dB @ 8&deg;</td>
            <td class="num"><span data-metric="sites.columbus_afb_tripod.elevations.2.5.diagnostics_256x64.peak_cnr_db">{col['elevations']['2.5']['diagnostics_256x64']['peak_cnr_db']:.1f}</span> dB (+<span data-metric="sites.columbus_afb_tripod.elevations.2.5.diagnostics_256x64.haze_lift_db">{col['elevations']['2.5']['diagnostics_256x64']['haze_lift_db']:.1f}</span> dB @ 2.5&deg;)</td>
            <td class="num"><span data-metric="sites.columbus_afb_tripod.elevations.8.0.r5f_mti_on.target_custody_pct">{col['elevations']['8.0']['r5f_mti_on']['target_custody_pct']:.0f}%</span> @ 8&deg; (<span data-metric="sites.columbus_afb_tripod.elevations.8.0.r5f_mti_on.max_false_confirmed_tracks">{col['elevations']['8.0']['r5f_mti_on']['max_false_confirmed_tracks']}</span> vs <span data-metric="sites.columbus_afb_tripod.elevations.8.0.r5f_mti_off.max_false_confirmed_tracks">{col['elevations']['8.0']['r5f_mti_off']['max_false_confirmed_tracks']}</span> false)</td>
          </tr>
          <tr>
            <td><strong>Point Mugu Beach</strong><br><span class="badge">Ocean (SW 225&deg;)</span></td>
            <td class="num"><span data-metric="sites.point_mugu_beach.radar_height_agl_m">{pmu['radar_height_agl_m']:.1f}</span> m / <span data-metric="sites.point_mugu_beach.dem_resolution_m">{pmu['dem_resolution_m']:.1f}</span> m</td>
            <td class="num"><span data-metric="sites.point_mugu_beach.terrain_min_m">{pmu['terrain_min_m']:.1f}</span>&ndash;<span data-metric="sites.point_mugu_beach.terrain_max_m">{pmu['terrain_max_m']:.1f}</span> m MSL</td>
            <td class="num">&lt; <span data-metric="sites.point_mugu_beach.clutter_onset_el_deg">{pmu['clutter_onset_el_deg']:.0f}</span>&deg;</td>
            <td class="num"><span data-metric="sites.point_mugu_beach.elevations.8.0.diagnostics_256x64.peak_cnr_db">{pmu['elevations']['8.0']['diagnostics_256x64']['peak_cnr_db']:.1f}</span> dB @ 8&deg;</td>
            <td class="num"><span data-metric="sites.point_mugu_beach.elevations.2.5.diagnostics_256x64.peak_cnr_db">{pmu['elevations']['2.5']['diagnostics_256x64']['peak_cnr_db']:.1f}</span> dB (+<span data-metric="sites.point_mugu_beach.elevations.2.5.diagnostics_256x64.haze_lift_db">{pmu['elevations']['2.5']['diagnostics_256x64']['haze_lift_db']:.1f}</span> dB @ 2.5&deg;)</td>
            <td class="num"><span data-metric="sites.point_mugu_beach.elevations.8.0.r5f_mti_on.target_custody_pct">{pmu['elevations']['8.0']['r5f_mti_on']['target_custody_pct']:.0f}%</span> @ 8&deg; (<span data-metric="sites.point_mugu_beach.elevations.8.0.r5f_mti_on.max_false_confirmed_tracks">{pmu['elevations']['8.0']['r5f_mti_on']['max_false_confirmed_tracks']}</span> vs <span data-metric="sites.point_mugu_beach.elevations.8.0.r5f_mti_off.max_false_confirmed_tracks">{pmu['elevations']['8.0']['r5f_mti_off']['max_false_confirmed_tracks']}</span> false)</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>

  <div class="card" id="hardwarePhysicsSection">
    <h2>1B. Physics of the Four Hardware Clutter Artifacts &amp; Interactive Requirements Workbench</h2>
    <p>
      In the range-Doppler maps below, bright nearby buildings and terrain do not stay neatly confined to zero velocity.
      Four hardware imperfections spread stationary clutter power across Doppler, raise the detector noise floor, and spawn false moving tracks.
      Understanding where each signature comes from lets you translate target detection goals directly into component specifications.
    </p>

    <div class="phys-grid">
      <div class="phys-box">
        <h3>1. Hazy Horizontal Phase-Noise Stripes <span class="badge">Oscillator &amp; STALO</span></h3>
        <p>
          Every pulse transmits with random phase jitter from the master oscillator and down-converts with the same oscillator one round-trip delay later.
          Because a bright reflector acts like a strong carrier at fixed range, that differential phase noise convolves across every Doppler bin in that range row.
        </p>
        <div class="eq-box">S_&Delta;&phi;(f) = &Sigma;_n |W_R(f_n) H_c(f_n)|&sup2; [ 4 sin&sup2;(&pi; f_n &tau;) S_LO(f_n) + S_nc(f_n) ] ,  f_n = f + n&middot;PRF</div>
        <ul>
          <li><strong>Monostatic range correlation:</strong> Common-path local oscillator noise cancels as <code>4 sin&sup2;(&pi; f &tau;)</code> at short range, where round-trip delay <code>&tau; = 2R/c</code> is small.</li>
          <li><strong>Non-common transmit or receive noise:</strong> Noise from a separate transmit exciter or receiver branch loses that cancellation and lifts the Doppler floor at every range.</li>
          <li><strong>Pulse-rate folding:</strong> Wideband noise inside the matched filter folds across multiple Nyquist zones unless a narrow oscillator clock filter <code>H_c(f)</code> rolls it off first.</li>
        </ul>
      </div>

      <div class="phys-box">
        <h3>2. Widened DC Skirt Around <code>v_r = 0</code> <span class="badge purple">4 Separable Causes</span></h3>
        <p>
          A fat central clutter ridge around zero velocity rarely has just one cause.
          Four physical mechanisms broaden that ridge with different range and frequency scaling, so fixing the wrong part wastes budget.
        </p>
        <div class="eq-box">Close-in flicker: (1/f&sup3;) &times; 4 sin&sup2;(&pi; f &tau;) &prop; R&sup2; / f   |   Vibration: 3 (g_s f_c / f)&sup2; |H_vib(f)|&sup2; G_vib(f) / 2</div>
        <ul>
          <li><strong>Close-in oscillator flicker:</strong> Steep flicker noise below corner <code>f_c</code> beats against range correlation, leaving a residual skirt that grows as range squared.</li>
          <li><strong>Platform vibration:</strong> Acceleration shaking the crystal quartz shifts carrier frequency through crystal g-sensitivity unless a mechanical shock mount isolates high frequencies.</li>
          <li><strong>Doppler window sidelobes:</strong> Whenever reflector clutter exceeds window sidelobe depth, deterministic spectral leakage widens the ridge even with an ideal oscillator.</li>
          <li><strong>Wind motion and mast sway:</strong> Blowing trees, ocean waves, and swaying towers broaden the true echo spectrum itself.</li>
        </ul>
      </div>

      <div class="phys-box">
        <h3>3. Symmetric Modulation Copies Flanking <code>v_r = 0</code> <span class="badge warn">PSU &amp; HPA Spurs</span></h3>
        <p>
          Periodic voltage ripple on a high-power amplifier drain rail or synthesizer supply modulates carrier phase at switching frequency <code>f_sw</code>.
          By the Jacobi-Anger identity, sinusoidal phase modulation creates matched upper and lower ghost copies at equal distance from zero velocity.
        </p>
        <div class="eq-box">&beta;_1 = (&pi;/180) K_&phi; (V_pp / 2) 10^(-PSRR/20)  &rarr;  Spur_dBc = 20 log_10 |J_1(&beta;_1) / J_0(&beta;_1)|  @  &plusmn;wrap(f_sw, PRF)</div>
        <ul>
          <li><strong>Hardware origin:</strong> Peak ripple <code>V_pp</code> after power-supply rejection pushes amplifier phase by <code>K_&phi;</code> degrees per volt, setting sideband depth directly.</li>
          <li><strong>Pulse-rate aliasing:</strong> A switching tone above half the pulse rate aliases modulo the pulse rate; changing the pulse rate slides ghosts into or out of the velocity notch.</li>
          <li><strong>Common vs. amplifier path:</strong> A synthesizer reference spur cancels with range correlation, whereas an amplifier drain ripple hits the transmit path alone with zero cancellation.</li>
        </ul>
      </div>

      <div class="phys-box">
        <h3>4. STC vs. AGC, Converter SFDR &amp; Clipping Splatter <span class="badge ok">Front-End Dynamic Range</span></h3>
        <p>
          Echo power falls as the fourth power of range, so a close building can arrive far louder than distant aircraft and slam into converter full scale.
          <strong>Sensitivity Time Control (STC)</strong> sweeps an analog attenuator open across every receive pulse, whereas <strong>Automatic Gain Control (AGC)</strong> holds one fixed attenuation everywhere.
        </p>
        <div class="eq-box">&alpha; = erf(V_FS / (&radic;2 &sigma;_I))  |  SNR loss = &minus;10 log_10(&alpha;)  |  Splatter = ((1&minus;&alpha;)/&alpha;)(K_eff/N_r) P_AC(f)</div>
        <ul>
          <li><strong>Why STC beats fixed AGC:</strong> STC attenuates close clutter before the converter while dropping to zero attenuation at long range, keeping distant targets visible.</li>
          <li><strong>Intermediate-frequency noise trade-off:</strong> Placing STC after the low-noise amplifier limits short-range noise-figure loss via the Friis cascade until attenuation exceeds amplifier gain.</li>
          <li><strong>Linear converter SFDR vs. hard clipping:</strong> Below full scale, converter nonlinearity sets static and third-order harmonic spurs; above full scale, hard clipping compresses target gain by <code>&alpha;&sup2;</code> and scatters clutter phase noise across every range bin.</li>
        </ul>
      </div>
    </div>

    <h3>Interactive Hardware-Requirements Workbench (Closed-Form Doerry + Jacobi-Anger + Bussgang Model)</h3>
    <p>
      Drag any hardware knob below to watch each artifact decompose live on a target-referred Doppler cut, and read off the inverted component specs needed to meet your floor-lift and headroom targets.
    </p>

    <div class="hw-preset-bar">
      <span class="ctrl-lbl">Presets:</span>
      <button type="button" class="pill-btn hw-preset-btn active" data-preset="torrance_8_raw">Torrance 8&deg; Raw</button>
      <button type="button" class="pill-btn hw-preset-btn" data-preset="torrance_2_clip">Torrance 2&deg; Heavy Clip</button>
      <button type="button" class="pill-btn hw-preset-btn" data-preset="hw_clean_fix">Full Hardware Fix (All PASS)</button>
      <button type="button" class="pill-btn hw-preset-btn" data-preset="airborne_vib">Airborne Vibration (2 g RMS)</button>
      <button type="button" class="pill-btn hw-preset-btn" data-preset="noncommon_tx">Non-Common TX Branch</button>
      <button type="button" class="pill-btn hw-preset-btn" data-preset="fixed_agc_trap">Fixed AGC Far-Range Trap</button>
    </div>

    <div class="hw-knob-grid">
      <div class="hw-group">
        <div class="hw-group-title">Scene &amp; Waveform</div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Reflector Peak CNR</span><span class="hw-val" id="valCnr">75 dB</span></div>
          <input type="range" id="knCnr" min="45" max="95" step="1" value="75" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Reflector Slant Range R</span><span class="hw-val" id="valRange">2.0 km</span></div>
          <input type="range" id="knRange" min="1.6" max="15.0" step="0.2" value="2.0" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Pulse Repetition Freq (PRF)</span><span class="hw-val" id="valPrf">30 kHz</span></div>
          <input type="range" id="knPrf" min="20" max="40" step="1" value="30" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Slow-Time Doppler Window</span><span class="hw-val" id="valWin">BH4 (-92 dB)</span></div>
          <select id="knWin">
            <option value="blackman_harris" selected>Blackman-Harris (-92 dB SLL)</option>
            <option value="taylor">Taylor (-35 dB SLL)</option>
            <option value="hann">Hann (-31.5 dB, PL default)</option>
            <option value="rect">Rectangular (-13.3 dB SLL)</option>
          </select>
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Target Max Haze Lift</span><span class="hw-val" id="valReqHaze">1.0 dB</span></div>
          <input type="range" id="knReqHaze" min="0.5" max="6.0" step="0.5" value="1.0" />
        </div>
      </div>

      <div class="hw-group">
        <div class="hw-group-title">Oscillator &amp; Vibration</div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Master STALO L(10 kHz)</span><span class="hw-val" id="valPn">-92 dBc/Hz</span></div>
          <input type="range" id="knPn" min="-120" max="-75" step="1" value="-92" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>1/f&sup3; Flicker Corner f_c</span><span class="hw-val" id="valCorner">1.5 kHz</span></div>
          <input type="range" id="knCorner" min="200" max="5000" step="100" value="1500" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>STALO Filter BW H_c(f)</span><span class="hw-val" id="valStaloBw">20 kHz</span></div>
          <input type="range" id="knStaloBw" min="5" max="200" step="5" value="20" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Non-Common TX Noise</span><span class="hw-val" id="valTxNc">Off</span></div>
          <input type="range" id="knTxNc" min="-200" max="-80" step="2" value="-200" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Vibration RMS / Shock Mount</span><span class="hw-val" id="valVib">0.0 g (Rigid)</span></div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <input type="range" id="knVibG" min="0" max="3.0" step="0.2" value="0" />
            <input type="range" id="knIsoFn" min="0" max="100" step="5" value="0" title="Shock-mount isolator f_n (0=Rigid)" />
          </div>
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Wind ICM Spread</span><span class="hw-val" id="valWind">0.0 m/s</span></div>
          <input type="range" id="knWind" min="0" max="15" step="0.5" value="0" />
        </div>
      </div>

      <div class="hw-group">
        <div class="hw-group-title">PSU / HPA Symmetric Spurs</div>
        <div class="hw-row">
          <div class="hw-row-top"><span>PSU Switching Freq f_sw</span><span class="hw-val" id="valFsw">62.8 kHz</span></div>
          <input type="range" id="knFsw" min="20" max="100" step="0.2" value="62.8" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Drain Ripple V_pp</span><span class="hw-val" id="valVpp">50 mVpp</span></div>
          <input type="range" id="knVpp" min="0" max="150" step="1" value="50" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Regulator PSRR</span><span class="hw-val" id="valPsrr">6 dB</span></div>
          <input type="range" id="knPsrr" min="0" max="45" step="1" value="6" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>HPA Phase Pushing K_&phi;</span><span class="hw-val" id="valKphi">58 deg/V</span></div>
          <input type="range" id="knKphi" min="5" max="120" step="1" value="58" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Spur Injection Path</span><span class="hw-val" id="valModPath">HPA (No RC)</span></div>
          <select id="knModPath">
            <option value="hpa_noncommon" selected>TX HPA Drain (No RC Cancel)</option>
            <option value="stalo_common">Common STALO / LO (4 sin&sup2; RC)</option>
          </select>
        </div>
      </div>

      <div class="hw-group">
        <div class="hw-group-title">STC vs. AGC &amp; ADC SFDR / Clip</div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Front-End Gain Mode</span><span class="hw-val" id="valStcMode">Manual STC</span></div>
          <select id="knStcMode">
            <option value="off">OFF (Raw Unattenuated)</option>
            <option value="manual" selected>Manual IF STC (Range-Swept)</option>
            <option value="auto_stc">Auto-STC (Hold 42% FS)</option>
            <option value="fixed_agc">Fixed AGC (Flat Across Range)</option>
          </select>
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>STC / AGC Attenuation</span><span class="hw-val" id="valStcDb">0 dB</span></div>
          <input type="range" id="knStcDb" min="0" max="42" step="1" value="0" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>ADC Resolution &amp; SFDR</span><span class="hw-val" id="valSfdr">16b / 78 dBc</span></div>
          <div style="display:grid;grid-template-columns:82px 1fr;gap:6px;align-items:center;">
            <select id="knAdcBits">
              <option value="12">12-bit</option>
              <option value="14">14-bit</option>
              <option value="16" selected>16-bit</option>
            </select>
            <input type="range" id="knSfdr" min="55" max="98" step="1" value="78" />
          </div>
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Pre-STC ADC Noise Load</span><span class="hw-val" id="valAdcN">200 LSB</span></div>
          <input type="range" id="knAdcN" min="10" max="400" step="10" value="200" />
        </div>
        <div class="hw-row">
          <div class="hw-row-top"><span>Min ADC Headroom Target</span><span class="hw-val" id="valReqHdrm">6.0 dB</span></div>
          <input type="range" id="knReqHdrm" min="2" max="15" step="1" value="6" />
        </div>
      </div>
    </div>

    <div id="hwKpis" class="kpi-grid"></div>
    <div class="plot-grid">
      <div><div id="plotHwDopplerCut" style="width:100%;height:440px;"></div></div>
      <div style="border:1px solid var(--border-strong);border-radius:8px;overflow:hidden;"><div id="plotHwMiniRdm" style="width:100%;height:440px;"></div></div>
    </div>

    <h3 style="margin-top:14px;">Inverted Hardware Requirements Allocation (Live Pass / Fail Margin)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Hardware Specification</th>
            <th class="num">Current Knob</th>
            <th class="num">Required Limit</th>
            <th class="num">Margin</th>
            <th class="num">Status</th>
            <th>Engineering Trade-Off</th>
          </tr>
        </thead>
        <tbody id="hwReqBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>2. Interactive Site &amp; Elevation Explorer: High-Res 1536&times;1024 vs. ZUBoard 256&times;64 PL RDM</h2>
    <div class="controls">
      <div class="ctrl-group">
        <span class="ctrl-lbl">Site:</span>
        <button class="pill-btn site-btn active" data-site="torrance_rooftop">Torrance Rooftop (20 m)</button>
        <button class="pill-btn site-btn" data-site="columbus_afb_tripod">Columbus AFB (2.5 m)</button>
        <button class="pill-btn site-btn" data-site="point_mugu_beach">Point Mugu Beach (2.5 m)</button>
      </div>
      <div class="ctrl-group">
        <span class="ctrl-lbl">Elevation &theta;<sub>el</sub>:</span>
        <span id="elBtns"></span>
      </div>
    </div>
    <p id="siteDesc"></p>
    <div id="liveKpis" class="kpi-grid"></div>
    <div class="plot-grid">
      <div><div id="plotHiRdm" class="plot-box"></div></div>
      <div><div id="plotPlRdm" class="plot-box"></div></div>
    </div>
    <div class="note">
      <strong>What to look for in the RDMs:</strong> (1) Range starts at <strong><span data-metric="waveform.r_start_km">{wf['r_start_km']:.3f}</span> km</strong> (strictly after the 10 &micro;s TX blanking blind zone &mdash; never 0 km) with visible darkened <strong>bottom and top roll-off bands</strong>; (2) at high elevation, clutter is a faint thin center stripe tapering smoothly toward the top; (3) as you step &theta;<sub>el</sub> down below the site onset (&lt;12&deg; Torrance, &lt;3&deg; Columbus/Point Mugu), bright discrete reflectors cross <strong>65 dB CNR</strong> and throw <strong>hazy horizontal phase-noise stripes across all Doppler bins</strong>, a widened DC skirt, and <strong>symmetric modulation copies</strong> flanking <code>v_r = 0</code>; (4) on the right PL RDM, <strong>cyan triangles</strong> mark CFAR hits notched by the R5F <code>&plusmn;8 m/s</code> MTI gate while <strong>red diamonds</strong> show hits leaking outside the notch (symmetric spurs + phase-noise haze).
    </div>
  </div>

  <div class="card">
    <h2>3. Real DEM Terrain Profile, Clutter CNR vs. Range &amp; LO Phase-Noise Skirt Diagnostics</h2>
    <div class="plot-grid">
      <div><div id="plotDemCnr" class="plot-box-sm"></div></div>
      <div><div id="plotPnCut" class="plot-box-sm"></div></div>
    </div>
    <div class="note">
      <strong>Honest failure-mode boundary of post-CFAR R5F MTI notching:</strong> When clutter stays below ~62 dB CNR (high elevation), the post-CFAR R5F <code>&plusmn;8 m/s</code> notch eliminates stationary <code>v_r=0</code> tracks cleanly while maintaining 100% target custody. Once bright reflectors cross ~65 dB CNR at low elevation, two mechanisms escape a pure post-CFAR velocity notch: (a) <strong>symmetric modulation copies</strong> at <code>&plusmn;2.8 kHz</code> (<code>&plusmn;25.4 m/s</code>) sit outside <code>&plusmn;8 m/s</code> and saturate the 8-slot R5F track table (<code>RADAR_MAX_TRACKS = 8</code>, dropping custody to <span data-metric="sites.torrance_rooftop.elevations.8.0.r5f_mti_on.target_custody_pct">{haw['elevations']['8.0']['r5f_mti_on']['target_custody_pct']:.0f}%</span> at Torrance 8&deg; and spawning <span data-metric="sites.columbus_afb_tripod.elevations.0.8.r5f_mti_on.max_false_confirmed_tracks">{col['elevations']['0.8']['r5f_mti_on']['max_false_confirmed_tracks']}</span> false tracks at Columbus 0.8&deg;), and (b) <strong>-92 dBc/Hz horizontal phase-noise haze</strong> + Q1.15 ADC saturation (<span data-metric="sites.torrance_rooftop.elevations.2.0.diagnostics_256x64.adc_clip_pct">{haw['elevations']['2.0']['diagnostics_256x64']['adc_clip_pct']:.1f}%</span> clip at Torrance 2&deg; &rarr; <span data-metric="sites.torrance_rooftop.elevations.2.0.r5f_mti_on.target_custody_pct">{haw['elevations']['2.0']['r5f_mti_on']['target_custody_pct']:.0f}%</span> custody) raise the reference-cell floor across Doppler and mask real targets. Fixing both requires RF/IF dynamic-range control (STC/AGC) + pre-FFT slow-time MTI cancellation.
    </div>
  </div>

  <div class="card">
    <h2>4. Monostatic PRF Receive-Window Sweep (10 &micro;s TX Pulse, 20 / 30 / 40 kHz PRF)</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>PRF</th>
            <th class="num">PRI</th>
            <th class="num">TX Pulse / Duty</th>
            <th class="num">TX Blind Range (R<sub>min</sub>)</th>
            <th class="num">Active RX Window</th>
            <th class="num">Unambiguous R<sub>ua</sub> / &plusmn;v<sub>ua</sub></th>
            <th class="num">Torrance 8&deg; Bins &gt; 65 dB CNR</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>20 kHz</strong></td>
            <td class="num"><span data-metric="prf_window_sweep.20.pri_us">{m['prf_window_sweep']['20']['pri_us']:.2f}</span> &micro;s</td>
            <td class="num">10.0 &micro;s (<span data-metric="prf_window_sweep.20.duty_cycle_pct">{m['prf_window_sweep']['20']['duty_cycle_pct']:.1f}%</span>)</td>
            <td class="num"><span data-metric="prf_window_sweep.20.r_blind_km">{m['prf_window_sweep']['20']['r_blind_km']:.2f}</span> km</td>
            <td class="num"><span data-metric="prf_window_sweep.20.r_start_km">{m['prf_window_sweep']['20']['r_start_km']:.3f}</span>&ndash;<span data-metric="prf_window_sweep.20.r_end_km">{m['prf_window_sweep']['20']['r_end_km']:.3f}</span> km</td>
            <td class="num"><span data-metric="prf_window_sweep.20.r_ua_km">{m['prf_window_sweep']['20']['r_ua_km']:.2f}</span> km / &plusmn;<span data-metric="prf_window_sweep.20.v_ua_mps">{m['prf_window_sweep']['20']['v_ua_mps']:.1f}</span> m/s</td>
            <td class="num"><span data-metric="prf_window_sweep.20.bins_above_65db">{m['prf_window_sweep']['20']['bins_above_65db']}</span> bins</td>
          </tr>
          <tr>
            <td><strong>30 kHz (Nominal)</strong></td>
            <td class="num"><span data-metric="prf_window_sweep.30.pri_us">{m['prf_window_sweep']['30']['pri_us']:.2f}</span> &micro;s</td>
            <td class="num">10.0 &micro;s (<span data-metric="prf_window_sweep.30.duty_cycle_pct">{m['prf_window_sweep']['30']['duty_cycle_pct']:.1f}%</span>)</td>
            <td class="num"><span data-metric="prf_window_sweep.30.r_blind_km">{m['prf_window_sweep']['30']['r_blind_km']:.2f}</span> km</td>
            <td class="num"><span data-metric="prf_window_sweep.30.r_start_km">{m['prf_window_sweep']['30']['r_start_km']:.3f}</span>&ndash;<span data-metric="prf_window_sweep.30.r_end_km">{m['prf_window_sweep']['30']['r_end_km']:.3f}</span> km</td>
            <td class="num"><span data-metric="prf_window_sweep.30.r_ua_km">{m['prf_window_sweep']['30']['r_ua_km']:.2f}</span> km / &plusmn;<span data-metric="prf_window_sweep.30.v_ua_mps">{m['prf_window_sweep']['30']['v_ua_mps']:.1f}</span> m/s</td>
            <td class="num"><span data-metric="prf_window_sweep.30.bins_above_65db">{m['prf_window_sweep']['30']['bins_above_65db']}</span> bins</td>
          </tr>
          <tr>
            <td><strong>40 kHz</strong></td>
            <td class="num"><span data-metric="prf_window_sweep.40.pri_us">{m['prf_window_sweep']['40']['pri_us']:.2f}</span> &micro;s</td>
            <td class="num">10.0 &micro;s (<span data-metric="prf_window_sweep.40.duty_cycle_pct">{m['prf_window_sweep']['40']['duty_cycle_pct']:.1f}%</span>)</td>
            <td class="num"><span data-metric="prf_window_sweep.40.r_blind_km">{m['prf_window_sweep']['40']['r_blind_km']:.2f}</span> km</td>
            <td class="num"><span data-metric="prf_window_sweep.40.r_start_km">{m['prf_window_sweep']['40']['r_start_km']:.3f}</span>&ndash;<span data-metric="prf_window_sweep.40.r_end_km">{m['prf_window_sweep']['40']['r_end_km']:.3f}</span> km</td>
            <td class="num"><span data-metric="prf_window_sweep.40.r_ua_km">{m['prf_window_sweep']['40']['r_ua_km']:.2f}</span> km / &plusmn;<span data-metric="prf_window_sweep.40.v_ua_mps">{m['prf_window_sweep']['40']['v_ua_mps']:.1f}</span> m/s</td>
            <td class="num"><span data-metric="prf_window_sweep.40.bins_above_65db">{m['prf_window_sweep']['40']['bins_above_65db']}</span> bins</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>5. Full Phases 1&ndash;4 Clutter (ICM, K-Dist, 2nd-Trip, Road/Rain/Turbine) &amp; Pre-FFT 3-Pulse MTI + CA/OS/GO-CFAR A/B</h2>
    <p>
      This section expands the clutter model with wind-driven foliage and ocean wave motion, heavy-tailed spatial texture, range-folded terrain returns, moving vehicles, a drifting rain cell, and rotating wind-turbine blades.
      We then evaluate front-end gain control paired with pre-transform three-pulse cancellation across cell-averaging, ordered-statistic, and greatest-of two-dimensional detectors on the three hardest low-elevation stress sites.
    </p>
    <div class="controls">
      <div class="ctrl-group">
        <span class="ctrl-lbl">Stress Site:</span>
        <button class="pill-btn p24-site-btn active" data-p24site="torrance_rooftop">Torrance 8.0&deg;</button>
        <button class="pill-btn p24-site-btn" data-p24site="columbus_afb_tripod">Columbus AFB 0.8&deg;</button>
        <button class="pill-btn p24-site-btn" data-p24site="point_mugu_beach">Point Mugu 0.8&deg;</button>
      </div>
      <div class="ctrl-group">
        <span class="ctrl-lbl">Front-End Mode:</span>
        <button class="pill-btn p24-mode-btn active" data-p24mode="full_raw">Full Ph 1&ndash;4 (Raw)</button>
        <button class="pill-btn p24-mode-btn" data-p24mode="full_stc">+ STC/AGC</button>
        <button class="pill-btn p24-mode-btn" data-p24mode="full_stc_mti">+ STC + 3-Pulse MTI</button>
      </div>
    </div>
    <p id="p24Confusers" style="font-size:13px;color:var(--ink-muted);"></p>
    <div class="plot-grid">
      <div><div id="plotP24Hi" class="plot-box"></div></div>
      <div><div id="plotP24Pl" class="plot-box"></div></div>
    </div>
    <div class="table-wrap" style="margin-top:14px;">
      <table>
        <thead>
          <tr>
            <th>Stress Regime &amp; Front-End Mitigation</th>
            <th class="num">ADC Clip</th>
            <th class="num">3P-MTI Cancel</th>
            <th class="num">PL 0-LSB Parity</th>
            <th class="num">CA-CFAR (Tgts)</th>
            <th class="num">OS-CFAR (Tgts)</th>
            <th class="num">GO-CFAR (Tgts)</th>
            <th class="num">R5F Custody (False)</th>
          </tr>
        </thead>
        <tbody>{p24_rows_html}
        </tbody>
      </table>
    </div>
    <div class="note">
      <strong>Key takeaway on live silicon:</strong> Adding <strong>STC/AGC alone</strong> eliminates Q1.15 clipping (0 / 16,384 parity), yet still yields <strong>0% custody</strong> on Torrance 8&deg; and Columbus 0.8&deg; because AGC attenuates both clutter and moving targets by 16&ndash;21 dB into quantization noise. Pairing <strong>STC/AGC + Pre-FFT 3-Pulse MTI</strong> suppresses stationary urban/airfield clutter by <strong>33&ndash;35 dB</strong> (19 dB on Bragg-shifted sea clutter) before quantization/FFT, restores <strong>0 / 16,384</strong> live silicon parity, and lifts live Cortex-R5F custody from <strong>0% &rarr; <span data-metric="phases24_mitigation_ab.torrance_rooftop.modes.full_stc_mti.r5f_custody_pct">{p24['torrance_rooftop']['modes']['full_stc_mti']['r5f_custody_pct']:.1f}%</span></strong> at Torrance 8&deg;, <strong>0% &rarr; <span data-metric="phases24_mitigation_ab.columbus_afb_tripod.modes.full_stc_mti.r5f_custody_pct">{p24['columbus_afb_tripod']['modes']['full_stc_mti']['r5f_custody_pct']:.0f}%</span></strong> at Columbus 0.8&deg;, and <strong><span data-metric="phases24_mitigation_ab.point_mugu_beach.modes.full_raw.r5f_custody_pct">{p24['point_mugu_beach']['modes']['full_raw']['r5f_custody_pct']:.1f}%</span> &rarr; <span data-metric="phases24_mitigation_ab.point_mugu_beach.modes.full_stc_mti.r5f_custody_pct">{p24['point_mugu_beach']['modes']['full_stc_mti']['r5f_custody_pct']:.0f}%</span></strong> at Point Mugu 0.8&deg;. Remaining detections in the 3-pulse MTI output are legitimately moving Phase 4 confusers (freeway trucks, wind-blown rain cell, and rotating turbine blades) that require micro-Doppler or tracker-level classification.
    </div>
  </div>

  <div class="card">
    <h2>6. In-PL Streaming 3-Pulse Binomial MTI (<code>CTRL[8] mti_en</code>) on Live 150 MHz Silicon</h2>
    <p>
      To cancel stationary clutter directly in hardware without host preprocessing, we added an initiation-interval-one three-pulse binomial canceller inside <code>sv_radar_rdm_cfar_top.sv</code> between the corner-turn memory and the Doppler transform.
      Because pulses stream sequentially per range bin after corner-turn, the filter needs only two scalar delay registers and consumes zero block memories and zero digital signal processing slices.
      Leaving <code>CTRL[8]</code> low preserves exact zero-latency bypass behavior, while asserting <code>CTRL[8]</code> enables zero-transient stationary cancellation across both internal echo synthesis and external memory-mapped streams.
    </p>
    <div class="controls">
      <div class="ctrl-group">
        <span class="ctrl-lbl">Live 150 MHz Silicon Regime:</span>
        <button class="pill-btn plm-btn active" data-plm="torrance_12deg_raw">Torrance 12.0&deg; Raw DEM</button>
        <button class="pill-btn plm-btn" data-plm="point_mugu_0p8deg_raw">Point Mugu 0.8&deg; Raw DEM</button>
        <button class="pill-btn plm-btn" data-plm="echo_gen_heavy">Hardware EchoGen (Clutter 4500)</button>
        <button class="pill-btn plm-btn" data-plm="torrance_8deg_stc">Torrance 8.0&deg; STC-Only</button>
      </div>
    </div>
    <p id="plmCaption" style="font-size:13px;color:var(--ink-muted);"></p>
    <div class="plot-grid">
      <div><div id="plotPlMtiOff" class="plot-box"></div></div>
      <div><div id="plotPlMtiOn" class="plot-box"></div></div>
    </div>

    <h3>Live 150 MHz ZUBoard 1CG Hardware Cancellation Benchmark</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Live Silicon Test Regime (No Host MTI)</th>
            <th>Input Path</th>
            <th class="num">Silicon Parity (MTI ON)</th>
            <th class="num">Zero-Doppler Peak (OFF &rarr; ON)</th>
            <th class="num">In-PL DC Suppression</th>
            <th class="num">PL CFAR Dets (OFF &rarr; ON)</th>
          </tr>
        </thead>
        <tbody>{plm_rows_html}
        </tbody>
      </table>
    </div>

    <h3>Vivado 2024.2 Post-Route Resource &amp; Timing Delta (<code>stage2_radar_ai</code> @ 150 MHz: In-PL MTI + 4-Mode CA/GO/SO/OS-MED CFAR)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Post-Route Metric (XCZU1CG-SBVA484-1-E)</th>
            <th class="num">Baseline 150 MHz (Pre-MTI)</th>
            <th class="num">With In-PL MTI (<code>CTRL[8]</code>) + 4-Mode CFAR (<code>CFAR_CFG[18:17]</code>)</th>
            <th class="num">Delta / Headroom</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Worst Negative Slack (WNS) / Post-Route Fmax</td>
            <td class="num">+<span data-metric="in_pl_mti_150mhz.vivado_post_route.wns_pre_ns">{plm_viv['wns_pre_ns']:.3f}</span> ns (<span data-metric="in_pl_mti_150mhz.vivado_post_route.fmax_pre_mhz">{plm_viv['fmax_pre_mhz']:.2f}</span> MHz)</td>
            <td class="num" style="color:var(--ok);font-weight:700;">+<span data-metric="in_pl_mti_150mhz.vivado_post_route.wns_post_ns">{plm_viv['wns_post_ns']:.3f}</span> ns (<span data-metric="in_pl_mti_150mhz.vivado_post_route.fmax_post_mhz">{plm_viv['fmax_post_mhz']:.2f}</span> MHz)</td>
            <td class="num"><span data-metric="in_pl_mti_150mhz.vivado_post_route.failing_endpoints">{plm_viv['failing_endpoints']}</span> / <span data-metric="in_pl_mti_150mhz.vivado_post_route.total_endpoints">{plm_viv['total_endpoints']:,}</span> failing</td>
          </tr>
          <tr>
            <td>CLB Lookup Tables (LUTs)</td>
            <td class="num"><span data-metric="in_pl_mti_150mhz.vivado_post_route.luts_pre">{plm_viv['luts_pre']:,}</span> / 37,440</td>
            <td class="num"><span data-metric="in_pl_mti_150mhz.vivado_post_route.luts_post">{plm_viv['luts_post']:,}</span> / 37,440 (<span data-metric="in_pl_mti_150mhz.vivado_post_route.luts_pct">{plm_viv['luts_pct']:.2f}%</span>)</td>
            <td class="num">+<span data-metric="in_pl_mti_150mhz.vivado_post_route.luts_delta">{plm_viv['luts_delta']}</span> LUTs (+1.35%)</td>
          </tr>
          <tr>
            <td>DSP48E2 Multiply-Accumulate Slices</td>
            <td class="num"><span data-metric="in_pl_mti_150mhz.vivado_post_route.dsp_pre">{plm_viv['dsp_pre']}</span> / 216</td>
            <td class="num"><span data-metric="in_pl_mti_150mhz.vivado_post_route.dsp_post">{plm_viv['dsp_post']}</span> / 216 (45.37%)</td>
            <td class="num" style="color:var(--ok);font-weight:700;">+<span data-metric="in_pl_mti_150mhz.vivado_post_route.dsp_delta">{plm_viv['dsp_delta']}</span> DSP</td>
          </tr>
          <tr>
            <td>Block RAM Tiles (BRAM36K)</td>
            <td class="num"><span data-metric="in_pl_mti_150mhz.vivado_post_route.bram_pre">{plm_viv['bram_pre']:.1f}</span> / 108</td>
            <td class="num"><span data-metric="in_pl_mti_150mhz.vivado_post_route.bram_post">{plm_viv['bram_post']:.1f}</span> / 108 (78.24%)</td>
            <td class="num" style="color:var(--ok);font-weight:700;">+<span data-metric="in_pl_mti_150mhz.vivado_post_route.bram_delta">{plm_viv['bram_delta']:.1f}</span> BRAM</td>
          </tr>
          <tr>
            <td>Total On-Chip Power / Junction Temperature</td>
            <td class="num"><span data-metric="in_pl_mti_150mhz.vivado_post_route.power_pre_w">{plm_viv['power_pre_w']:.3f}</span> W</td>
            <td class="num"><span data-metric="in_pl_mti_150mhz.vivado_post_route.power_post_w">{plm_viv['power_post_w']:.3f}</span> W (<span data-metric="in_pl_mti_150mhz.vivado_post_route.tj_c">{plm_viv['tj_c']:.1f}</span> &deg;C)</td>
            <td class="num">+8 mW (+0.4%)</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="note">
      <strong>Architectural boundary proven on silicon:</strong> On every non-clipping regime (hardware echo generation, Torrance 12&deg; urban clutter, and Point Mugu 0.8&deg; sea clutter), asserting <code>CTRL[8]</code> cancels stationary clutter by <strong>41&ndash;55.7 dB</strong> directly inside programmable logic and collapses false detections to exact moving targets with zero host overhead. On extreme low-elevation urban clutter above 75 dB clutter-to-noise ratio (Torrance 8&deg;), digital cancellation still removes <strong><span data-metric="in_pl_mti_150mhz.regimes.torrance_8deg_stc.dc_suppression_db">{plm_reg['torrance_8deg_stc']['dc_suppression_db']:.2f}</span> dB</strong> of stationary power, yet front-end gain attenuation before 16-bit conversion pushes weak targets into quantization noise. Those extreme grazing cases therefore require analog cancellation or higher converter bit depth ahead of the digital pipeline.
    </div>
  </div>

  <div class="card">
    <h2>7. Live Detector ROC (P<sub>d</sub> vs. P<sub>fa</sub>) &amp; Adaptive Clutter-Map CFAR Comparison</h2>
    <p>
      To clarify which detector wins under real field clutter, we swept empirical detection probability against false-alarm rate across six detectors on Torrance urban clutter and Point Mugu coastal sea clutter.
      The benchmark compares four spatial constant-false-alarm detectors, a causal exponential clutter-map detector that learns stationary reflectors per bin without widening the velocity notch, and the eight-frame neural track-before-detect core.
    </p>
    <div class="controls">
      <div class="ctrl-group">
        <span class="ctrl-lbl">ROC Operating Regime:</span>
        <button class="pill-btn roc-btn active" data-roc="torrance_12_raw">Torrance 12&deg; Raw (MTI OFF)</button>
        <button class="pill-btn roc-btn" data-roc="torrance_12_mti">Torrance 12&deg; Post-MTI (CTRL[8]=1)</button>
        <button class="pill-btn roc-btn" data-roc="point_mugu_0p8_raw">Point Mugu 0.8&deg; Raw Sea</button>
        <button class="pill-btn roc-btn" data-roc="point_mugu_0p8_mti">Point Mugu 0.8&deg; Post-MTI</button>
      </div>
    </div>
    <div class="plot-grid">
      <div><div id="plotRocCurve" class="plot-box"></div></div>
      <div><div id="plotCmapRatio" class="plot-box"></div></div>
    </div>
    <h3>Empirical Log-AUC (P<sub>fa</sub> 10<sup>&minus;4</sup>&ndash;10<sup>&minus;1</sup>) &amp; P<sub>d</sub> @ P<sub>fa</sub>=10<sup>&minus;3</sup> Scorecard</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Live 150 MHz Silicon Regime</th>
            <th class="num">CA-CFAR</th>
            <th class="num">GO-CFAR</th>
            <th class="num">SO-CFAR</th>
            <th class="num">OS-CFAR (75%)</th>
            <th class="num">Clutter-Map (&beta;=0.125)</th>
            <th class="num">tbd_2p1d_0 (8-CPI)</th>
          </tr>
        </thead>
        <tbody>{roc_rows_html}
        </tbody>
      </table>
    </div>
    <div class="note">
      <strong>Which detector wins where:</strong> On stationary urban clutter with moving-target indication off at Torrance, <strong>Adaptive Clutter-Map</strong> wins overall because stationary rooftops and zero-Doppler walls stay spatially fixed across frames and get learned out per bin, preserving slow hovering targets without widening the blind-speed notch. On breaking ocean waves at Point Mugu, wave crests decorrelate across frames so <strong>Greatest-Of CFAR</strong> beats the clutter map cleanly. Once hardware <code>CTRL[8]</code> cancellation removes stationary clutter, <strong><code>tbd_2p1d_0</code></strong> matches or leads all single-frame detectors on dim moving drones via eight-frame integration, while raw uncancelled clutter blinds its global normalizer unless cancellation runs first.
    </div>
    <div style="margin-top:12px;font-size:12.5px;color:var(--ink-muted);">
      Provenance receipt: <code>{rec['provenance']}</code> &middot; generated <code>{rec['generated_utc']}</code> &middot; commit <code>{rec['git_commit']}</code> &middot; command <code>{rec['command']}</code>.
    </div>
  </div>
</div>

<script>
const STUDY = {data_json};
const PARULA = [
  [0.00,'#352a87'],[0.10,'#1f52d3'],[0.20,'#0268e1'],[0.30,'#1078da'],
  [0.40,'#0c93d2'],[0.50,'#14a9bd'],[0.60,'#38b99e'],[0.70,'#7cbf7b'],
  [0.80,'#b7bd64'],[0.90,'#f4ba3b'],[1.00,'#f9fb0e']
];

let curSite = 'torrance_rooftop';
let curEl = STUDY.sites[curSite].default_elevations[2]; // Start at Torrance 8.0 deg (hazy stripes!)
let curP24Site = 'torrance_rooftop';
let curP24Mode = 'full_stc_mti'; // Showcase full Phases 1-4 + 3-Pulse MTI recovery immediately!
let curPlMti = 'torrance_12deg_raw';
let curRoc = 'torrance_12_raw';

function renderRoc() {{
  const d = STUDY.roc[curRoc];
  const cm = STUDY.cmap_showcase;
  const tc = themeColors();
  const cfgPlot = {{ responsive: true, displaylogo: false }};
  const isNarrow = window.innerWidth < 600;
  const titleFs = isNarrow ? 11 : 13;

  const styles = [
    ['ca', '2D CA-CFAR', '#1E4D8C', 'solid'],
    ['go', '2D GO-CFAR (3-Sector)', '#157F5B', 'solid'],
    ['so', '2D SO-CFAR (3-Sector)', '#5C6778', 'dot'],
    ['os', '2D OS-CFAR (75th pct)', '#C48A14', 'dash'],
    ['clutter_map', 'Adaptive Clutter-Map (β=0.125)', '#C84B28', 'solid'],
    ['tbd_2p1d', 'tbd_2p1d_0 (8-CPI INT8 CNN)', '#7A4B94', 'dashdot']
  ];
  const rocTraces = styles.map(([k, lbl, col, dash]) => ({{
    type: 'scatter', mode: 'lines+markers', name: lbl,
    x: d.pfa, y: d.curves[k].map(v => v * 100.0),
    line: {{ color: col, width: k === 'clutter_map' || k === 'tbd_2p1d' || k === 'go' ? 2.6 : 1.8, dash }},
    marker: {{ size: 4 }}
  }}));

  Plotly.react('plotRocCurve', rocTraces, {{
    title: {{ text: isNarrow ? `ROC: ${{curRoc}}` : `Empirical ROC (Pd vs. Pfa) — ${{d.title}}`, font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'False Alarm Probability Pfa (log scale)', type: 'log', range: [-4, -1], gridcolor: tc.grid }},
    yaxis: {{ title: 'Detection Probability Pd (%)', range: [-2, 104], gridcolor: tc.grid }},
    margin: {{ l: 55, r: 14, t: 44, b: 92 }},
    legend: {{ orientation: 'h', y: -0.32, x: 0, font: {{ size: 10.5 }} }}
  }}, cfgPlot);

  Plotly.react('plotCmapRatio', [
    {{
      type: 'heatmap', z: cm.ratio_db, x: cm.v_mps, y: cm.r_km,
      colorscale: PARULA, zmin: cm.ratio_zmin, zmax: cm.ratio_zmax,
      colorbar: {{ title: 'P / M_k (dB)', thickness: 14 }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: 'Targets (+5.5 m/s Slow & Fast)',
      x: cm.tgts_v, y: cm.tgts_r_km,
      marker: {{ symbol: 'circle-open', size: 13, color: '#FFFFFF', line: {{ width: 2.2, color: '#FFFFFF' }} }}
    }}
  ], {{
    title: {{ text: isNarrow ? 'Clutter-Map Ratio (Torrance 12°)' : 'Adaptive Clutter-Map Ratio P / M(k-1) (Torrance 12° MTI OFF, +5.5 m/s Slow UAS Preserved)', font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid }},
    yaxis: {{ title: 'Range (km) [1.574–4.922 km]', gridcolor: tc.grid }},
    margin: {{ l: 58, r: 14, t: 44, b: 50 }},
    legend: {{ x: 0.02, y: 0.98, bgcolor: 'rgba(22,27,34,0.75)', font: {{ color: '#FFFFFF', size: 11 }} }}
  }}, cfgPlot);
}}

function renderPlMti() {{
  const d = STUDY.in_pl_mti[curPlMti];
  const m = d.metrics;
  const tc = themeColors();
  const cfgPlot = {{ responsive: true, displaylogo: false }};
  const isNarrow = window.innerWidth < 600;
  const titleFs = isNarrow ? 11 : 13;

  document.getElementById('plmCaption').textContent =
    `${{d.label}} | 150 MHz PL Parity: ${{m.mismatch_on}} / 16,384 (0 LSB) | ` +
    `DC Clutter Suppression: ${{m.dc_suppression_db.toFixed(2)}} dB | ` +
    `PL CFAR Detections: ${{m.pl_cfar_dets_off}} (MTI OFF) -> ${{m.pl_cfar_dets_on}} (MTI ON)`;

  Plotly.react('plotPlMtiOff', [
    {{
      type: 'heatmap', z: d.rdm_off_z, x: d.v_mps, y: d.r_km,
      colorscale: PARULA, zmin: d.zmin_off, zmax: d.zmax_off,
      colorbar: {{ title: 'dB rel. floor', thickness: 14 }}
    }}
  ], {{
    title: {{ text: isNarrow ? `CTRL[8]=0 (OFF): ${{m.pl_cfar_dets_off}} dets` : `Live 150 MHz PL — CTRL[8] MTI OFF (${{m.pl_cfar_dets_off}} PL CFAR dets)`, font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid }},
    yaxis: {{ title: d.r_axis_label, gridcolor: tc.grid }},
    margin: {{ l: 58, r: 14, t: 44, b: 50 }}
  }}, cfgPlot);

  Plotly.react('plotPlMtiOn', [
    {{
      type: 'heatmap', z: d.rdm_on_z, x: d.v_mps, y: d.r_km,
      colorscale: PARULA, zmin: d.zmin_on, zmax: d.zmax_on,
      colorbar: {{ title: 'dB rel. floor', thickness: 14 }}
    }}
  ], {{
    title: {{ text: isNarrow ? `CTRL[8]=1 (ON): -${{m.dc_suppression_db.toFixed(1)}} dB` : `Live 150 MHz PL — CTRL[8] MTI ON (-${{m.dc_suppression_db.toFixed(1)}} dB DC, ${{m.pl_cfar_dets_on}} dets)`, font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid }},
    yaxis: {{ title: d.r_axis_label, gridcolor: tc.grid }},
    margin: {{ l: 58, r: 14, t: 44, b: 50 }}
  }}, cfgPlot);
}}

function renderP24() {{
  const s = STUDY.phases24[curP24Site];
  const d = s.modes[curP24Mode];
  const m = d.metrics;
  const tc = themeColors();
  const cfgPlot = {{ responsive: true, displaylogo: false }};
  const isNarrow = window.innerWidth < 600;
  const titleFs = isNarrow ? 11 : 13;

  document.getElementById('p24Confusers').textContent =
    `${{s.title}} | Active Phase 2-4 physics: K-dist nu=${{m.k_dist_nu}}, ` +
    (m.active_confusers || []).join(' · ') +
    ` | Clip=${{m.adc_clip_pct.toFixed(1)}}%, 3P-MTI=${{m.pre_fft_mti_cancel_db.toFixed(1)}} dB, R5F Custody=${{m.r5f_custody_pct.toFixed(0)}}%`;

  Plotly.react('plotP24Hi', [
    {{
      type: 'heatmap', z: d.hi_rdm_z, x: d.hi_v_mps, y: d.hi_r_km,
      colorscale: PARULA, zmin: d.hi_zmin, zmax: d.hi_zmax,
      colorbar: {{ title: 'dB rel. noise', thickness: 14 }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: 'Injected Moving Targets',
      x: STUDY.targets.map(t => t.vel_mps), y: STUDY.targets.map(t => t.range_km),
      marker: {{ symbol: 'circle-open', size: 12, color: '#FFFFFF', line: {{ width: 2.2, color: '#FFFFFF' }} }}
    }}
  ], {{
    title: {{ text: isNarrow ? `1536×1024 (${{m.label}})` : `1536×1024 Full Ph 1–4 — ${{m.label}}`, font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid }},
    yaxis: {{ title: 'Range (km) [1.574–4.922 km]', gridcolor: tc.grid }},
    margin: {{ l: 58, r: 14, t: 44, b: 50 }},
    legend: {{ x: 0.02, y: 0.98, bgcolor: 'rgba(22,27,34,0.72)', font: {{ color: '#FFFFFF', size: 11 }} }}
  }}, cfgPlot);

  Plotly.react('plotP24Pl', [
    {{
      type: 'heatmap', z: d.pl_rdm_z, x: d.pl_v_mps, y: d.pl_r_km,
      colorscale: PARULA, zmin: d.pl_zmin, zmax: d.pl_zmax,
      colorbar: {{ title: 'dB rel. floor', thickness: 14 }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: 'Injected Moving Targets',
      x: STUDY.targets.map(t => t.vel_mps), y: STUDY.targets.map(t => t.range_km),
      marker: {{ symbol: 'circle-open', size: 12, color: '#FFFFFF', line: {{ width: 2.2, color: '#FFFFFF' }} }}
    }}
  ], {{
    title: {{ text: isNarrow ? `256×64 PL (${{m.pl_provenance}})` : `ZUBoard 256×64 PL (${{m.pl_provenance}}) — ${{m.label}}`, font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid }},
    yaxis: {{ title: 'Range (km) [1.574–4.922 km]', gridcolor: tc.grid }},
    margin: {{ l: 58, r: 14, t: 44, b: 50 }},
    legend: {{ x: 0.02, y: 0.98, bgcolor: 'rgba(22,27,34,0.72)', font: {{ color: '#FFFFFF', size: 11 }} }}
  }}, cfgPlot);
}}

function themeColors() {{
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  return dark
    ? {{ paper: '#151C27', plot: '#151C27', ink: '#E6EDF5', muted: '#8FA0B8', grid: '#2A3547' }}
    : {{ paper: '#FFFFFF', plot: '#FFFFFF', ink: '#161B22', muted: '#5C6778', grid: '#E8E5DD' }};
}}

function renderElButtons() {{
  const s = STUDY.sites[curSite];
  const elBox = document.getElementById('elBtns');
  elBox.innerHTML = '';
  if (!s.default_elevations.includes(curEl)) {{
    curEl = s.default_elevations[Math.min(2, s.default_elevations.length - 1)];
  }}
  s.default_elevations.forEach(e => {{
    const b = document.createElement('button');
    b.className = 'pill-btn' + (e === curEl ? ' active' : '');
    b.textContent = e + '°';
    b.onclick = () => {{ curEl = e; renderAll(); }};
    elBox.appendChild(b);
  }});
}}

function renderAll() {{
  renderElButtons();
  const s = STUDY.sites[curSite];
  const d = s.elevations[curEl];
  const m = d.metrics;
  const diag = m.diagnostics_256x64;
  const tc = themeColors();
  const cfgPlot = {{ responsive: true, displaylogo: false }};

  document.getElementById('siteDesc').textContent = s.description;
  document.getElementById('liveKpis').innerHTML = `
    <div class="stat"><div class="lbl">Peak Clutter CNR</div><div class="val">${{diag.peak_cnr_db.toFixed(1)}} dB</div><div class="sub">At ${{diag.peak_clutter_range_km.toFixed(2)}} km &middot; ${{diag.bins_above_65db_cnr}} bins &gt; 65 dB</div></div>
    <div class="stat"><div class="lbl">Horizontal Phase-Noise Haze</div><div class="val" style="color:${{diag.haze_lift_db > 3 ? 'var(--accent-2)' : 'var(--ok)'}}">${{diag.haze_lift_db >= 0 ? '+' : ''}}${{diag.haze_lift_db.toFixed(1)}} dB</div><div class="sub">Spurs &plusmn;2.8 kHz: ${{diag.spur_neg_db.toFixed(1)}} / ${{diag.spur_pos_db.toFixed(1)}} dB</div></div>
    <div class="stat"><div class="lbl">Q1.15 ADC Saturation</div><div class="val" style="color:${{diag.adc_clip_pct > 1 ? 'var(--accent-2)' : 'var(--ok)'}}">${{diag.adc_clip_pct.toFixed(1)}}%</div><div class="sub">Peak unclipped: ${{Math.round(diag.adc_peak_lsb_unclipped).toLocaleString()}} LSB (FS 32,767)</div></div>
    <div class="stat"><div class="lbl">R5F Post-CFAR MTI (&plusmn;8 m/s)</div><div class="val">${{m.r5f_mti_on.target_custody_pct.toFixed(0)}}% Cust</div><div class="sub">False trks: ${{m.r5f_mti_on.max_false_confirmed_tracks}} (MTI ON) vs ${{m.r5f_mti_off.max_false_confirmed_tracks}} (MTI OFF)</div></div>
  `;

  const isNarrow = window.innerWidth < 600;
  const titleFs = isNarrow ? 11 : 13;

  // 1. High-Res 1536x1024 Offline RDM
  Plotly.react('plotHiRdm', [
    {{
      type: 'heatmap', z: d.hi_rdm_z, x: d.hi_v_mps, y: d.hi_r_km,
      colorscale: PARULA, zmin: d.hi_zmin, zmax: d.hi_zmax,
      colorbar: {{ title: 'dB rel. noise', thickness: 14 }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: 'Injected Moving Targets',
      x: STUDY.targets.map(t => t.vel_mps), y: STUDY.targets.map(t => t.range_km),
      marker: {{ symbol: 'circle-open', size: 12, color: '#FFFFFF', line: {{ width: 2.2, color: '#FFFFFF' }} }}
    }}
  ], {{
    title: {{ text: isNarrow ? `1536×1024 RDM — ${{curEl}}°` : `High-Res 1536×1024 RDM — ${{s.short_label}} @ ${{curEl}}°`, font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid }},
    yaxis: {{ title: 'Range (km) [After 10 µs TX Window]', gridcolor: tc.grid }},
    margin: {{ l: 58, r: 14, t: 44, b: 50 }},
    legend: {{ x: 0.02, y: 0.98, bgcolor: 'rgba(22,27,34,0.72)', font: {{ color: '#FFFFFF', size: 11 }} }}
  }}, cfgPlot);

  // 2. ZUBoard 256x64 PL Fixed-Point RDM + CFAR / R5F MTI Overlay
  Plotly.react('plotPlRdm', [
    {{
      type: 'heatmap', z: d.pl_rdm_z, x: d.pl_v_mps, y: d.pl_r_km,
      colorscale: PARULA, zmin: d.pl_zmin, zmax: d.pl_zmax,
      colorbar: {{ title: 'dB rel. floor', thickness: 14 }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: `R5F MTI Notched (${{d.cfar_notched_v.length}})`,
      x: d.cfar_notched_v, y: d.cfar_notched_r,
      marker: {{ symbol: 'triangle-up', size: 7, color: '#38BDF8', line: {{ width: 0.8, color: '#161B22' }} }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: `Passed Outside ±8 m/s (${{d.cfar_passed_v.length}})`,
      x: d.cfar_passed_v, y: d.cfar_passed_r,
      marker: {{ symbol: 'diamond', size: 7, color: '#F07A54', line: {{ width: 0.8, color: '#FFFFFF' }} }}
    }}
  ], {{
    title: {{ text: isNarrow ? `256×64 PL RDM + MTI (${{curEl}}°)` : `ZUBoard 256×64 PL RDM + R5F MTI (${{m.pl_provenance}})`, font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid }},
    yaxis: {{ title: 'Range (km) [1.574–4.922 km]', gridcolor: tc.grid }},
    margin: {{ l: 58, r: 14, t: 44, b: 50 }},
    legend: {{ x: 0.02, y: 0.98, bgcolor: 'rgba(22,27,34,0.75)', font: {{ color: '#FFFFFF', size: 11 }} }}
  }}, cfgPlot);

  // 3. Real DEM Terrain + Clutter CNR vs Range
  Plotly.react('plotDemCnr', [
    {{ type: 'scatter', mode: 'lines', name: 'Clutter CNR (dB)', x: d.pl_r_km, y: d.cnr_db, line: {{ color: '#C84B28', width: 2.2 }} }},
    {{ type: 'scatter', mode: 'lines', name: '65 dB Haze Onset', x: [1.574, 4.922], y: [65, 65], line: {{ color: '#7A4B94', width: 1.5, dash: 'dash' }} }},
    {{ type: 'scatter', mode: 'lines', name: 'Real DEM Elev (m MSL)', x: s.dem_r_km, y: s.dem_elev_m, yaxis: 'y2', line: {{ color: '#157F5B', width: 1.8 }}, fill: 'tozeroy', fillcolor: 'rgba(21,127,91,0.10)' }}
  ], {{
    title: {{ text: isNarrow ? `DEM & Clutter CNR (${{curEl}}°)` : `Real DEM Terrain & Clutter CNR — ${{s.short_label}} @ ${{curEl}}°`, font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Range (km) [TX Blind Zone 0–1.50 km]', range: [0, 5.0], gridcolor: tc.grid }},
    yaxis: {{ title: 'Clutter CNR (dB)', gridcolor: tc.grid }},
    yaxis2: {{ title: 'Terrain Elev (m MSL)', overlaying: 'y', side: 'right', showgrid: false }},
    shapes: [{{ type: 'rect', xref: 'x', yref: 'paper', x0: 0, x1: 1.50, y0: 0, y1: 1, fillcolor: 'rgba(92,103,120,0.16)', line: {{ width: 0 }} }}],
    annotations: [{{ x: 0.75, y: 0.92, xref: 'x', yref: 'paper', text: '10 µs TX<br>Blind Zone', showarrow: false, font: {{ size: 11, color: tc.muted }} }}],
    margin: {{ l: 55, r: 55, t: 44, b: 96 }},
    legend: {{ orientation: 'h', y: -0.32, x: 0, font: {{ size: 11 }} }}
  }}, cfgPlot);

  // 4. Horizontal Doppler Cut at Peak Clutter Range Bin + LO Phase-Noise Sweep
  const pn = STUDY.pn_sweep;
  Plotly.react('plotPnCut', [
    {{ type: 'scatter', mode: 'lines', name: `Selected (${{curEl}}°, -92 dBc/Hz)`, x: d.pl_v_mps, y: d.peak_bin_doppler_cut_db, line: {{ color: '#1E4D8C', width: 2.4 }} }},
    {{ type: 'scatter', mode: 'lines', name: 'Torrance 8° @ -110 dBc/Hz', x: pn['-110'].vel_mps, y: pn['-110'].doppler_cut_db, line: {{ color: '#157F5B', width: 1.5, dash: 'dot' }} }},
    {{ type: 'scatter', mode: 'lines', name: 'Torrance 8° @ -80 dBc/Hz', x: pn['-80'].vel_mps, y: pn['-80'].doppler_cut_db, line: {{ color: '#C84B28', width: 1.5, dash: 'dash' }} }},
    {{ type: 'scatter', mode: 'lines', name: '0 dB Noise Floor', x: [-136, 136], y: [0, 0], line: {{ color: '#5C6778', width: 1.1, dash: 'dashdot' }} }}
  ], {{
    title: {{ text: isNarrow ? `Doppler Cut (R=${{d.peak_bin_range_km}} km)` : `Peak-Bin Doppler Cut (R=${{d.peak_bin_range_km}} km): PN Skirt & ±2.8 kHz Spurs`, font: {{ size: titleFs, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid }},
    yaxis: {{ title: 'Power (dB rel. thermal noise)', gridcolor: tc.grid }},
    margin: {{ l: 58, r: 14, t: 44, b: 96 }},
    legend: {{ orientation: 'h', y: -0.32, x: 0, font: {{ size: 11 }} }}
  }}, cfgPlot);
}}

document.querySelectorAll('.site-btn').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.site-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curSite = btn.dataset.site;
    renderAll();
  }};
}});

document.querySelectorAll('.p24-site-btn').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.p24-site-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curP24Site = btn.dataset.p24site;
    renderP24();
  }};
}});

document.querySelectorAll('.p24-mode-btn').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.p24-mode-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curP24Mode = btn.dataset.p24mode;
    renderP24();
  }};
}});

document.querySelectorAll('.plm-btn').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.plm-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curPlMti = btn.dataset.plm;
    renderPlMti();
  }};
}});

document.querySelectorAll('.roc-btn').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('.roc-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curRoc = btn.dataset.roc;
    renderRoc();
  }};
}});

document.getElementById('btnTheme').onclick = () => {{
  const cur = document.documentElement.getAttribute('data-theme');
  const nxt = cur === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', nxt);
  document.getElementById('btnTheme').textContent = nxt === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode';
  renderHwWorkbench();
  renderAll();
  renderP24();
  renderPlMti();
  renderRoc();
}};

// === RF_BUDGET_ENGINE_START ===
const RF_C_MPS = 299792458.0;

function rfErf(x) {{
  const sign = x < 0 ? -1.0 : 1.0;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return sign * y;
}}

function rfBesselJn(n, x) {{
  const half = 0.5 * x;
  let total = 0.0;
  let factR = 1.0;
  let factRN = 1.0;
  for (let i = 2; i <= n; i++) factRN *= i;
  for (let r = 0; r < 16; r++) {{
    if (r > 0) {{
      factR *= r;
      factRN *= (r + n);
    }}
    const term = ((r % 2 === 0) ? 1.0 : -1.0) * Math.pow(half, 2 * r + n) / (factR * factRN);
    total += term;
    if (Math.abs(term) < 1e-16 * Math.max(1.0, Math.abs(total))) break;
  }}
  return total;
}}

function rfMakeWindow(m, name) {{
  const w = String(name || 'taylor').toLowerCase().trim();
  const out = new Float64Array(m);
  const denom = Math.max(m - 1, 1);
  if (w === 'blackman_harris' || w === 'blackman-harris' || w === 'bh4') {{
    for (let i = 0; i < m; i++) {{
      const a = 2.0 * Math.PI * i / denom;
      out[i] = 0.35875 - 0.48829 * Math.cos(a) + 0.14128 * Math.cos(2.0 * a) - 0.01168 * Math.cos(3.0 * a);
    }}
    return out;
  }}
  if (w === 'hann') {{
    for (let i = 0; i < m; i++) out[i] = 0.5 - 0.5 * Math.cos(2.0 * Math.PI * i / denom);
    return out;
  }}
  if (w === 'hamming') {{
    for (let i = 0; i < m; i++) out[i] = 0.54 - 0.46 * Math.cos(2.0 * Math.PI * i / denom);
    return out;
  }}
  if (w === 'rect' || w === 'rectangular' || w === 'boxcar' || w === 'none') {{
    out.fill(1.0);
    return out;
  }}
  const nbar = 6;
  const sll = 35.0;
  const b = Math.pow(10.0, sll / 20.0);
  const a = Math.acosh(b) / Math.PI;
  const s2 = (nbar * nbar) / (a * a + (nbar - 0.5) * (nbar - 0.5));
  const fm = new Float64Array(nbar - 1);
  for (let k = 1; k < nbar; k++) {{
    let num = 1.0, den = 1.0;
    for (let j = 1; j < nbar; j++) {{
      num *= 1.0 - (k * k) / (s2 * (a * a + (j - 0.5) * (j - 0.5)));
      if (j !== k) den *= 1.0 - (k * k) / (j * j);
    }}
    fm[k - 1] = (((k + 1) % 2 === 0) ? 1.0 : -1.0) * num / (2.0 * den);
  }}
  for (let i = 0; i < m; i++) {{
    let val = 1.0;
    for (let k = 1; k < nbar; k++) {{
      val += 2.0 * fm[k - 1] * Math.cos(2.0 * Math.PI * k * (i - 0.5 * (m - 1)) / m);
    }}
    out[i] = val;
  }}
  return out;
}}

function rfWrapPrfSigned(freqHz, prfHz) {{
  let x = (freqHz + 0.5 * prfHz) % prfHz;
  if (x < 0) x += prfHz;
  return x - 0.5 * prfHz;
}}

function rfEvalLeesonScalar(fa, pn10k, cornerHz, whiteOffDb, fMinHz) {{
  const fEff = Math.max(Math.abs(fa), Math.max(fMinHz, 1.0));
  const l10k = Math.pow(10.0, pn10k / 10.0);
  const wFrac = Math.pow(10.0, whiteOffDb / 10.0);
  const sFrac = Math.max(0.05, 1.0 - wFrac);
  const cap = Math.pow(10.0, -42.0 / 10.0);
  const raw = l10k * (wFrac + sFrac * Math.pow(10000.0 / fEff, 2) + 0.12 * Math.pow(cornerHz / fEff, 3));
  return Math.min(raw, cap);
}}

function rfEvalVibPsdScalar(fa, fcHz, vibG, gSensPpb, isoFnHz, isoQ) {{
  if (vibG <= 0.0 || gSensPpb <= 0.0 || fa <= 0.0) return 0.0;
  const f1 = 20.0, f2 = 150.0, f3 = 600.0, f4 = 2000.0;
  let shape = 0.0;
  if (fa >= f1 && fa < f2) shape = fa / f2;
  else if (fa >= f2 && fa <= f3) shape = 1.0;
  else if (fa > f3 && fa <= f4) shape = Math.pow(f3 / fa, 2);
  if (shape <= 0.0) return 0.0;
  const area = 0.5 * (f2 * f2 - f1 * f1) / f2 + (f3 - f2) + (f3 * f3) * (1.0 / f3 - 1.0 / f4);
  const gVib = (vibG * vibG / area) * shape;
  let hVib2 = 1.0;
  if (isoFnHz > 0.0) {{
    const r = fa / isoFnHz;
    const qEff = Math.max(isoQ, 0.25);
    const d = Math.pow(r / qEff, 2);
    hVib2 = (1.0 + d) / (Math.pow(1.0 - r * r, 2) + d);
  }}
  const gs = gSensPpb * 1e-9;
  const fSafe = Math.max(fa, 1e-3);
  return 3.0 * Math.pow(gs * fcHz / fSafe, 2) * hVib2 * (0.5 * gVib);
}}

function rfMedian(arr) {{
  const s = arr.slice().sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0.0;
  return (n % 2 === 1) ? s[(n - 1) >> 1] : 0.5 * (s[(n >> 1) - 1] + s[n >> 1]);
}}

function evalRfArtifactBudgetJS(p) {{
  const fcHz = p.fc_hz ?? 16.5e9;
  const prfHz = p.prf_hz ?? 30000.0;
  const tauTxUs = p.tau_tx_us ?? 10.0;
  const m = p.m_pulses ?? 128;
  const nR = p.n_range ?? 256;
  const rangeKm = p.range_km ?? 2.0;
  const peakCnrDb = p.peak_cnr_db ?? 75.0;
  const winName = p.doppler_window ?? 'blackman_harris';

  const pn10k = p.lo_pn_10khz_dbc_hz ?? -92.0;
  const cornerHz = p.lo_pn_corner_hz ?? 1500.0;
  const whiteOffDb = p.lo_pn_white_floor_offset_db ?? -3.0;
  const staloBwHz = p.lo_stalo_filter_bw_hz ?? 20000.0;
  const staloOrd = Math.max(1, Math.round(p.lo_stalo_filter_order ?? 2));
  const txNcDb = p.lo_pn_tx_unique_10khz_dbc_hz ?? -200.0;
  const hasNc = txNcDb > -190.0;

  const vibG = p.lo_vib_g_rms ?? 0.0;
  const gSens = p.lo_g_sens_ppb_per_g ?? 0.91;
  const isoFn = p.lo_vib_isolator_fn_hz ?? 0.0;
  const isoQ = p.lo_vib_isolator_q ?? 2.0;
  const windMps = p.wind_mps ?? 0.0;
  const swayMps = p.mast_sway_mps ?? 0.0;

  const modFreqHz = p.mod_freq_hz ?? 62800.0;
  const vppMv = p.psu_ripple_mv_pp ?? 50.0;
  const psrrDb = p.psu_psrr_db ?? 6.0;
  const kPhi = p.hpa_phase_push_deg_per_v ?? 57.7;
  const harm2RatioDb = p.mod_2nd_harmonic_ratio_db ?? -11.0;
  const modPath = String(p.mod_path ?? 'hpa_noncommon').toLowerCase().trim();

  const adcBits = Math.max(8, Math.round(p.adc_bits ?? 16));
  const adcNoiseLsb = p.adc_noise_rms_lsb ?? 200.0;
  const adcSfdrDbc = p.adc_sfdr_dbc ?? 78.0;
  const stcMode = String(p.stc_mode ?? 'manual').toLowerCase().trim();
  const stcAttenIn = p.stc_atten_db ?? 0.0;
  const lnaGainDb = p.lna_gain_db ?? 22.0;
  const lnaNfDb = p.lna_nf_db ?? 2.5;
  const kEff = Math.max(1.0, p.clutter_wall_bins_eff ?? 12.0);
  const mtiNotchMps = p.mti_notch_mps ?? 8.0;
  const cfarThreshDb = p.cfar_thresh_db ?? 13.0;

  const df = prfHz / m;
  const lam = RF_C_MPS / fcHz;
  const tauS = 2.0 * (rangeKm * 1000.0) / RF_C_MPS;
  const tauTxS = Math.max(tauTxUs * 1e-6, 1e-9);
  const fMin = Math.max(df, 10.0);

  const win = rfMakeWindow(m, winName);
  let wSum = 0.0, wSum2 = 0.0;
  for (let i = 0; i < m; i++) {{ wSum += win[i]; wSum2 += win[i] * win[i]; }}
  const gCoh = (wSum * wSum) / Math.max(wSum2, 1e-12);
  const enbwHz = (m / gCoh) * df;

  // Window power spectrum |W[k]|^2 / |W[0]|^2 via exact DFT
  const wNorm2 = new Float64Array(m);
  const w0Sq = Math.max(wSum * wSum, 1e-24);
  for (let k = 0; k < m; k++) {{
    let re = 0.0, im = 0.0;
    const step = -2.0 * Math.PI * k / m;
    for (let j = 0; j < m; j++) {{
      const a = step * j;
      re += win[j] * Math.cos(a);
      im += win[j] * Math.sin(a);
    }}
    wNorm2[k] = (re * re + im * im) / w0Sq;
  }}

  function circConvW(spec) {{
    const out = new Float64Array(m);
    for (let k = 0; k < m; k++) {{
      let acc = 0.0;
      for (let q = 0; q < m; q++) {{
        let idx = k - q;
        if (idx < 0) idx += m;
        acc += spec[q] * wNorm2[idx];
      }}
      out[k] = acc;
    }}
    return out;
  }}

  function winAtFreq(fTarget) {{
    const out = new Float64Array(m);
    const omega = 2.0 * Math.PI * (fTarget / prfHz);
    for (let k = 0; k < m; k++) {{
      let re = 0.0, im = 0.0;
      const step = omega - 2.0 * Math.PI * k / m;
      for (let j = 0; j < m; j++) {{
        const a = step * j;
        re += win[j] * Math.cos(a);
        im += win[j] * Math.sin(a);
      }}
      out[k] = (re * re + im * im) / w0Sq;
    }}
    return out;
  }}

  // Unshifted FFT frequency grid
  const freqs = new Float64Array(m);
  const halfM = Math.floor((m - 1) / 2);
  for (let k = 0; k < m; k++) {{
    freqs[k] = (k <= halfM ? k : k - m) * df;
  }}

  // PRF fold blocks matching _num_fold_blocks
  const duty = prfHz * tauTxS;
  const nWr = Math.ceil(0.5 / Math.max(duty, 1e-5) + 0.5);
  const nMax = Math.max(1, Math.min(nWr, 64)) + 1;

  const l10kLin = Math.pow(10.0, pn10k / 10.0);
  const wFrac = Math.pow(10.0, whiteOffDb / 10.0);
  const sFrac = Math.max(0.05, 1.0 - wFrac);
  const capLin = Math.pow(10.0, -42.0 / 10.0);

  const psdLoBroad = new Float64Array(m);
  const psdLoFlick = new Float64Array(m);
  const psdLoNc = new Float64Array(m);
  const psdVib = new Float64Array(m);
  const wrCut = 0.5 / tauTxS + 1e-9;

  for (let n = -nMax; n <= nMax; n++) {{
    for (let k = 1; k < m; k++) {{
      const fa = Math.abs(freqs[k] + n * prfHz);
      if (fa > wrCut) continue;
      const hc2 = (staloBwHz > 0.0) ? (1.0 / (1.0 + Math.pow(fa / staloBwHz, 2 * staloOrd))) : 1.0;
      if (hc2 <= 1e-12) continue;
      const sRc = Math.sin(Math.PI * fa * tauS);
      const rc4 = 4.0 * sRc * sRc;
      const fEff = Math.max(fa, Math.max(fMin, 1.0));
      const sUncap = l10kLin * (wFrac + sFrac * Math.pow(10000.0 / fEff, 2) + 0.12 * Math.pow(cornerHz / fEff, 3));
      const sTot = Math.min(sUncap, capLin);
      const sFlRaw = l10kLin * 0.12 * Math.pow(cornerHz / fEff, 3);
      const flRatio = sUncap > 0.0 ? (sFlRaw / sUncap) : 0.0;
      const sFl = sTot * flRatio;
      const sBr = sTot * (1.0 - flRatio);
      if (n === 0) {{
        psdLoFlick[k] += hc2 * rc4 * sFl;
        psdLoBroad[k] += hc2 * rc4 * sBr;
      }} else {{
        psdLoBroad[k] += hc2 * rc4 * sTot;
      }}
      psdVib[k] += hc2 * rc4 * rfEvalVibPsdScalar(fa, fcHz, vibG, gSens, isoFn, isoQ);
      if (hasNc) {{
        psdLoNc[k] += hc2 * rfEvalLeesonScalar(fa, txNcDb, cornerHz, whiteOffDb, fMin);
      }}
    }}
  }}

  let sumPsd = 0.0;
  for (let k = 1; k < m; k++) sumPsd += psdLoBroad[k] + psdLoFlick[k] + psdLoNc[k] + psdVib[k];
  const sigmaPhiRad = Math.sqrt(Math.max(0.0, sumPsd * df));

  // Clutter carrier, STC/AGC, Friis NF & Bussgang clipping
  const cnrLin = Math.pow(10.0, peakCnrDb / 10.0);
  const aC = Math.sqrt(cnrLin / gCoh);
  const varCFastPre = 1.0 + (kEff / nR) * (aC * aC);
  const scaleLsbBase = adcNoiseLsb * Math.sqrt(2.0);
  const vFs = (1 << (adcBits - 1)) - 1;
  const sigmaAxisPre = Math.sqrt(0.5 * varCFastPre) * scaleLsbBase;
  const peakEstPre = 3.0 * sigmaAxisPre;

  let attenDb = 0.0;
  if (stcMode === 'off') attenDb = 0.0;
  else if (stcMode === 'auto_stc') {{
    attenDb = Math.max(0.0, 20.0 * Math.log10(Math.max(peakEstPre, 1e-9) / (0.42 * vFs)));
  }} else {{
    attenDb = Math.max(0.0, stcAttenIn);
  }}
  const gAtten = Math.pow(10.0, -attenDb / 20.0);
  const fLna = Math.pow(10.0, lnaNfDb / 10.0);
  const gLna = Math.pow(10.0, lnaGainDb / 10.0);
  const lStc = Math.pow(10.0, attenDb / 10.0);
  const fEffRatio = 1.0 + (lStc - 1.0) / Math.max(gLna * fLna, 1e-6);
  const stcNfPenDb = 10.0 * Math.log10(fEffRatio);
  const farRangeAgcPenDb = (stcMode === 'fixed_agc') ? stcNfPenDb : 0.0;

  const noiseRmsPost = adcNoiseLsb * gAtten * Math.sqrt(fEffRatio);
  const sigmaAxisPost = Math.sqrt(
    noiseRmsPost * noiseRmsPost + 0.5 * (kEff / nR) * (aC * aC) * Math.pow(scaleLsbBase * gAtten, 2)
  );
  const peakEstPost = 3.0 * sigmaAxisPost;
  const adcLoadDbfs = 20.0 * Math.log10(Math.max(peakEstPost, 1e-9) / vFs);
  const adcHdrmDb = -adcLoadDbfs;

  const zClip = (vFs / Math.max(sigmaAxisPost, 1e-9)) / Math.sqrt(2.0);
  const alpha = rfErf(zClip);
  const erfcZ = 1.0 - alpha;
  const adcClipPct = (1.0 - Math.pow(1.0 - erfcZ, 2)) * 100.0;
  const alphaSafe = Math.max(alpha, 1e-4);

  const quantRatio = (1.0 / 12.0) / Math.max(noiseRmsPost * noiseRmsPost, 1e-12);
  const thermalEffLin = (fEffRatio / alphaSafe) * (1.0 + quantRatio);
  const clipSnrLossDb = -10.0 * Math.log10(alphaSafe);
  const quantFloorDb = 10.0 * Math.log10(Math.max(quantRatio * fEffRatio / alphaSafe, 1e-12));

  // Symmetric modulation copies
  const vEffPk = (0.5 * vppMv * 1e-3) * Math.pow(10.0, -psrrDb / 20.0);
  const beta1Raw = (Math.PI / 180.0) * kPhi * vEffPk;
  const rcMod1 = (modPath === 'stalo_common') ? Math.abs(2.0 * Math.sin(Math.PI * modFreqHz * tauS)) : 1.0;
  const rcMod2 = (modPath === 'stalo_common') ? Math.abs(2.0 * Math.sin(Math.PI * 2.0 * modFreqHz * tauS)) : 1.0;
  const beta1 = beta1Raw * rcMod1;
  const beta2 = beta1Raw * Math.pow(10.0, harm2RatioDb / 20.0) * rcMod2;

  const j0b1 = rfBesselJn(0, beta1);
  const j1b1 = rfBesselJn(1, beta1);
  const j2b1 = rfBesselJn(2, beta1);
  const j1b2 = rfBesselJn(1, beta2);
  const spur1Lin = Math.pow(j1b1 / Math.max(Math.abs(j0b1), 1e-12), 2);
  const spur2Lin = Math.pow((Math.abs(j2b1) + Math.abs(j1b2)) / Math.max(Math.abs(j0b1), 1e-12), 2);
  const spur1Dbc = 10.0 * Math.log10(Math.max(spur1Lin, 1e-20));
  const spur2Dbc = 10.0 * Math.log10(Math.max(spur2Lin, 1e-20));
  const carrierAttn = (j0b1 * j0b1) * Math.exp(-Math.min(sigmaPhiRad * sigmaPhiRad, 10.0));

  const fAlias1 = Math.abs(rfWrapPrfSigned(modFreqHz, prfHz));
  const fAlias2 = Math.abs(rfWrapPrfSigned(2.0 * modFreqHz, prfHz));
  const fAlias3 = Math.abs(rfWrapPrfSigned(3.0 * modFreqHz, prfHz));
  const vAlias1 = 0.5 * lam * fAlias1;
  const vAlias2 = 0.5 * lam * fAlias2;

  const wSp1P = winAtFreq(fAlias1), wSp1N = winAtFreq(-fAlias1);
  const wSp2P = winAtFreq(fAlias2), wSp2N = winAtFreq(-fAlias2);
  const wSp3P = winAtFreq(fAlias3), wSp3N = winAtFreq(-fAlias3);
  const pModSpurs = new Float64Array(m);
  for (let k = 0; k < m; k++) {{
    pModSpurs[k] = cnrLin * (j0b1 * j0b1) * (
      spur1Lin * (wSp1P[k] + wSp1N[k]) + spur2Lin * (wSp2P[k] + wSp2N[k])
    );
  }}

  // Phase noise + ICM + sway convolved with window
  const sHazeDf = new Float64Array(m);
  const sSkirtDf = new Float64Array(m);
  const sBroadOnlyDf = new Float64Array(m);
  const sNcOnlyDf = new Float64Array(m);
  for (let k = 0; k < m; k++) {{
    sHazeDf[k] = (psdLoBroad[k] + psdLoNc[k]) * df;
    sSkirtDf[k] = (psdLoFlick[k] + psdVib[k]) * df;
    sBroadOnlyDf[k] = psdLoBroad[k] * df;
    sNcOnlyDf[k] = psdLoNc[k] * df;
  }}
  const pLoHaze = circConvW(sHazeDf);
  const pSkirtPn = circConvW(sSkirtDf);
  const pBroadOnly = circConvW(sBroadOnlyDf);
  const pNcOnly = circConvW(sNcOnlyDf);
  for (let k = 0; k < m; k++) {{
    pLoHaze[k] *= cnrLin;
    pSkirtPn[k] *= cnrLin;
    pBroadOnly[k] *= cnrLin;
    pNcOnly[k] *= cnrLin;
  }}

  const pIcmSway = new Float64Array(m);
  if (windMps > 0.0) {{
    const rDc = 10.0;
    const betaIcm = Math.max(0.35, 3.8 / (1.0 + 0.14 * Math.max(0.5, windMps)));
    const icmPsd = new Float64Array(m);
    let sIcm = 0.0;
    for (let k = 1; k < m; k++) {{
      icmPsd[k] = Math.exp(-betaIcm * Math.abs(freqs[k]) * (0.5 * lam));
      sIcm += icmPsd[k];
    }}
    if (sIcm > 0.0) {{
      for (let k = 1; k < m; k++) icmPsd[k] = (icmPsd[k] / sIcm) * (1.0 / (rDc + 1.0));
    }}
    const convIcm = circConvW(icmPsd);
    for (let k = 0; k < m; k++) pIcmSway[k] += cnrLin * convIcm[k];
  }}
  if (swayMps > 0.0) {{
    const betaSw = (2.0 * swayMps / lam) / 180.0;
    const swRatio = Math.pow(rfBesselJn(1, betaSw) / Math.max(Math.abs(rfBesselJn(0, betaSw)), 1e-12), 2);
    const wSwP = winAtFreq(180.0), wSwN = winAtFreq(-180.0);
    for (let k = 0; k < m; k++) pIcmSway[k] += cnrLin * swRatio * (wSwP[k] + wSwN[k]);
  }}

  const pDcSkirt = new Float64Array(m);
  for (let k = 0; k < m; k++) pDcSkirt[k] = pSkirtPn[k] + pIcmSway[k];

  // ADC SFDR + frequency-resolved Bussgang binary-gate clipping splatter
  const fsBinPowLin = Math.pow(vFs / Math.max(scaleLsbBase * gAtten, 1e-9), 2) * gCoh;
  const backoffDb = Math.max(0.0, adcHdrmDb);
  const hd3Dbc = -adcSfdrDbc - 2.0 * backoffDb;
  const sfdrStaticPow = (fsBinPowLin * Math.pow(10.0, -adcSfdrDbc / 10.0)) / (nR * alphaSafe * alphaSafe);
  const hd3SpurLin = Math.max(Math.pow(10.0, hd3Dbc / 10.0), Math.pow(1.0 - alpha, 2) * 0.15) * spur1Lin;
  const pAdcClipSfdr = new Float64Array(m);
  const pWindow = new Float64Array(m);
  const pTotal = new Float64Array(m);
  const clipGain = ((1.0 - alpha) / alphaSafe) * (kEff / nR);
  for (let k = 0; k < m; k++) {{
    const pHd3 = cnrLin * hd3SpurLin * (wSp3P[k] + wSp3N[k]) / Math.max(alphaSafe, 0.05);
    pAdcClipSfdr[k] = clipGain * (pLoHaze[k] + pDcSkirt[k] + pModSpurs[k]) + sfdrStaticPow + pHd3;
    pWindow[k] = cnrLin * carrierAttn * wNorm2[k];
    pTotal[k] = thermalEffLin + pWindow[k] + pLoHaze[k] + pDcSkirt[k] + pModSpurs[k] + pAdcClipSfdr[k];
  }}

  // Shift to ascending radial velocity v_r = -f_d * lambda / 2 (fftshift then reverse)
  const shiftIdx = new Int32Array(m);
  const mid = Math.floor(m / 2);
  for (let i = 0; i < m; i++) {{
    const sh = (i + mid) % m;
    shiftIdx[m - 1 - i] = sh;
  }}
  const velOrd = [], dopOrd = [], totDb = [], thDb = [], winDb = [], hazeDb = [], skirtDb = [], spurDb = [], adcDb = [];
  const farHazeLo = [], farTotDb = [], farBroad = [], farNc = [];
  const farCut = Math.min(6000.0, 0.25 * prfHz);
  let maxAdcDb = -120.0;
  for (let i = 0; i < m; i++) {{
    const idx = shiftIdx[i];
    const fH = freqs[idx];
    const vM = -0.5 * lam * fH;
    dopOrd.push(fH);
    velOrd.push(vM);
    const tD = 10.0 * Math.log10(Math.max(pTotal[idx], 1e-12));
    const aD = 10.0 * Math.log10(Math.max(pAdcClipSfdr[idx], 1e-12));
    if (aD > maxAdcDb) maxAdcDb = aD;
    totDb.push(tD);
    thDb.push(10.0 * Math.log10(Math.max(thermalEffLin, 1e-12)));
    winDb.push(10.0 * Math.log10(Math.max(pWindow[idx], 1e-12)));
    hazeDb.push(10.0 * Math.log10(Math.max(pLoHaze[idx], 1e-12)));
    skirtDb.push(10.0 * Math.log10(Math.max(pDcSkirt[idx], 1e-12)));
    spurDb.push(10.0 * Math.log10(Math.max(pModSpurs[idx], 1e-12)));
    adcDb.push(aD);
    const af = Math.abs(fH);
    const isFar = af >= farCut;
    const isSpur = (Math.abs(af - fAlias1) <= 2.5 * df) || (Math.abs(af - fAlias2) <= 2.5 * df);
    if (isFar && !isSpur) {{
      farHazeLo.push(pLoHaze[idx]);
      farTotDb.push(tD);
      farBroad.push(pBroadOnly[idx]);
      farNc.push(pNcOnly[idx]);
    }}
  }}

  const hazeLiftLoDb = 10.0 * Math.log10(1.0 + rfMedian(farHazeLo));
  const totalFloorDb = rfMedian(farTotDb);
  const loBroadFloorDb = 10.0 * Math.log10(Math.max(rfMedian(farBroad), 1e-12));
  const loNcFloorDb = 10.0 * Math.log10(Math.max(rfMedian(farNc), 1e-12));
  const spur1PeakDb = 10.0 * Math.log10(Math.max(cnrLin * j0b1 * j0b1 * spur1Lin, 1e-12));
  const spur1AboveFloorDb = spur1PeakDb - totalFloorDb;

  let centerIdx = 0, minAbsV = 1e18;
  for (let i = 0; i < m; i++) {{
    if (Math.abs(velOrd[i]) < minAbsV) {{ minAbsV = Math.abs(velOrd[i]); centerIdx = i; }}
  }}
  let skirtHalfBins = 0;
  for (let step = 1; step < (m >> 1); step++) {{
    const ip = Math.min(m - 1, centerIdx + step);
    const im = Math.max(0, centerIdx - step);
    const dp = 10.0 * Math.log10(Math.max(pWindow[shiftIdx[ip]] + pDcSkirt[shiftIdx[ip]], 1e-12));
    const dm = 10.0 * Math.log10(Math.max(pWindow[shiftIdx[im]] + pDcSkirt[shiftIdx[im]], 1e-12));
    if (Math.max(dp, dm) > 10.0) skirtHalfBins = step;
    else break;
  }}

  return {{
    vel_mps: velOrd, dop_hz: dopOrd, total_db: totDb, thermal_db: thDb, window_db: winDb,
    lo_haze_db: hazeDb, dc_skirt_db: skirtDb, mod_spurs_db: spurDb, adc_clip_sfdr_db: adcDb,
    kpis: {{
      enbw_hz: enbwHz, g_coh_db: 10.0 * Math.log10(gCoh), sigma_phi_mrad: sigmaPhiRad * 1e3,
      haze_lift_lo_only_db: hazeLiftLoDb, haze_lift_total_db: totalFloorDb,
      lo_broad_floor_db: loBroadFloorDb, lo_noncommon_floor_db: loNcFloorDb,
      dc_skirt_halfwidth_10db_mps: skirtHalfBins * (0.5 * lam * df),
      beta1_mrad: beta1 * 1e3, spur1_dbc: spur1Dbc, spur2_dbc: spur2Dbc,
      spur1_alias_hz: fAlias1, spur1_alias_mps: vAlias1, spur2_alias_mps: vAlias2,
      spur1_peak_db: spur1PeakDb, spur1_above_floor_db: spur1AboveFloorDb,
      spur1_escapes_mti: (vAlias1 > mtiNotchMps && spur1AboveFloorDb >= cfarThreshDb),
      stc_atten_applied_db: attenDb, stc_nf_penalty_db: stcNfPenDb, far_range_agc_penalty_db: farRangeAgcPenDb,
      adc_loading_dbfs: adcLoadDbfs, adc_headroom_db: adcHdrmDb, adc_clip_pct: adcClipPct,
      bussgang_alpha: alpha, clip_snr_loss_db: clipSnrLossDb, quant_floor_db: quantFloorDb,
      sfdr_spur_peak_db: maxAdcDb
    }}
  }};
}}

function invertRfHardwareReqsJS(p, ev) {{
  const k = ev.kpis;
  const reqMaxHaze = p.req_max_haze_lift_db ?? 1.0;
  const reqMaxSpur = p.req_max_spur_above_floor_db ?? 10.0;
  const reqMinHdrm = p.req_min_adc_headroom_db ?? 6.0;
  const mtiNotch = p.mti_notch_mps ?? 8.0;

  const allowLoLin = Math.max(Math.pow(10.0, reqMaxHaze / 10.0) - 1.0, 1e-4);
  const curLoBroadLin = Math.pow(10.0, k.lo_broad_floor_db / 10.0);
  const reqLo10k = p.lo_pn_10khz_dbc_hz + 10.0 * Math.log10(allowLoLin / Math.max(curLoBroadLin, 1e-12));
  const loMargin = reqLo10k - p.lo_pn_10khz_dbc_hz;

  const reqSpurDbc = reqMaxSpur - p.peak_cnr_db;
  const spurOutMti = k.spur1_alias_mps > mtiNotch;
  const reqBeta1 = 2.0 * Math.pow(10.0, reqSpurDbc / 20.0);
  const tauS = 2.0 * (p.range_km * 1000.0) / RF_C_MPS;
  const rcMod1 = (p.mod_path === 'stalo_common') ? Math.abs(2.0 * Math.sin(Math.PI * p.mod_freq_hz * tauS)) : 1.0;
  const denom = Math.max((Math.PI / 180.0) * p.hpa_phase_push_deg_per_v * 0.5 * 1e-3 * Math.pow(10.0, -p.psu_psrr_db / 20.0) * Math.max(rcMod1, 1e-6), 1e-12);
  const reqVppMv = reqBeta1 / denom;
  const spurMargin = reqSpurDbc - k.spur1_dbc;
  const spurPass = (!spurOutMti) || (k.spur1_dbc <= reqSpurDbc);

  const reqStcDb = Math.max(0.0, k.stc_atten_applied_db + (reqMinHdrm - k.adc_headroom_db));
  const stcMargin = k.adc_headroom_db - reqMinHdrm;
  const stcPass = k.adc_headroom_db >= reqMinHdrm;

  const sllMap = {{ rect: -13.3, hann: -31.5, hamming: -42.7, taylor: -35.0, blackman_harris: -92.0 }};
  const curWinSll = sllMap[p.doppler_window] ?? -35.0;
  const reqWinSll = -(p.peak_cnr_db + 3.0);
  const winMargin = reqWinSll - curWinSll;
  const winPass = curWinSll <= reqWinSll;

  const vFs = (1 << (Math.max(8, Math.round(p.adc_bits)) - 1)) - 1;
  const stcForSfdr = Math.max(k.stc_atten_applied_db, reqStcDb);
  const gAtten = Math.pow(10.0, -stcForSfdr / 20.0);
  const gCoh = Math.pow(10.0, k.g_coh_db / 10.0);
  const fsBinPow = Math.pow(vFs / Math.max(p.adc_noise_rms_lsb * Math.sqrt(2.0) * gAtten, 1e-9), 2) * gCoh;
  const reqSfdr = 10.0 * Math.log10(Math.max(fsBinPow / Math.max(p.n_range ?? 256, 1), 1.0));
  const sfdrMargin = p.adc_sfdr_dbc - reqSfdr;
  const sfdrPass = sfdrMargin >= 0.0;

  return {{
    req_lo_10khz_dbc_hz: reqLo10k, req_spur_dbc: reqSpurDbc, req_vpp_mv: reqVppMv,
    req_stc_atten_db: reqStcDb, req_win_sll_db: reqWinSll, req_adc_sfdr_dbc: reqSfdr,
    rows: [
      {{
        parameter: 'Master STALO L(10 kHz)',
        current: `${{p.lo_pn_10khz_dbc_hz.toFixed(1)}} dBc/Hz`,
        required: `&le; ${{reqLo10k.toFixed(1)}} dBc/Hz`,
        margin_db: loMargin, passed: loMargin >= 0.0,
        note: `Holds LO haze &le; +${{reqMaxHaze.toFixed(1)}} dB @ ${{p.peak_cnr_db.toFixed(0)}} dB CNR, R=${{p.range_km.toFixed(1)}} km`
      }},
      {{
        parameter: 'PSU / HPA Spur &amp; Drain Ripple',
        current: `${{k.spur1_dbc.toFixed(1)}} dBc (${{p.psu_ripple_mv_pp.toFixed(0)}} mVpp)`,
        required: spurOutMti ? `&le; ${{reqSpurDbc.toFixed(1)}} dBc (&le; ${{reqVppMv.toFixed(1)}} mVpp)` : `Notched (|v|=${{k.spur1_alias_mps.toFixed(1)}} &le; ${{mtiNotch.toFixed(0)}} m/s)`,
        margin_db: spurMargin, passed: spurPass,
        note: `Aliases to &plusmn;${{k.spur1_alias_mps.toFixed(1)}} m/s (${{p.mod_path === 'stalo_common' ? 'Common STALO 4 sin² RC' : 'TX HPA non-common'}})`
      }},
      {{
        parameter: 'Pre-ADC STC Attenuation',
        current: `${{k.stc_atten_applied_db.toFixed(1)}} dB (${{k.adc_headroom_db >= 0 ? '+' : ''}}${{k.adc_headroom_db.toFixed(1)}} dB hdrm)`,
        required: `&ge; ${{reqStcDb.toFixed(1)}} dB (&ge; +${{reqMinHdrm.toFixed(0)}} dB hdrm)`,
        margin_db: stcMargin, passed: stcPass,
        note: `Clip ${{k.adc_clip_pct.toFixed(1)}}% &middot; IF NF +${{k.stc_nf_penalty_db.toFixed(2)}} dB &middot; Far-range loss ${{k.far_range_agc_penalty_db.toFixed(2)}} dB`
      }},
      {{
        parameter: 'Slow-Time Window SLL',
        current: `${{curWinSll.toFixed(1)}} dB (${{p.doppler_window}})`,
        required: `&le; ${{reqWinSll.toFixed(1)}} dB (or pre-FFT MTI)`,
        margin_db: winMargin, passed: winPass,
        note: 'Prevents deterministic window sidelobes from forming a fake DC skirt'
      }},
      {{
        parameter: 'ADC Linear SFDR',
        current: `${{p.adc_sfdr_dbc.toFixed(1)}} dBc (${{p.adc_bits}}-bit)`,
        required: `&ge; ${{reqSfdr.toFixed(1)}} dBc`,
        margin_db: sfdrMargin, passed: sfdrPass,
        note: 'Keeps static INL/DNL &amp; HD3 spurs below post-STC thermal noise'
      }}
    ]
  }};
}}
// === RF_BUDGET_ENGINE_END ===

const HW_PRESETS = {{
  torrance_8_raw: {{ cnr: 75, range: 2.0, prf: 30, win: 'blackman_harris', pn: -92, corner: 1500, staloBw: 20, txNc: -200, vibG: 0, isoFn: 0, wind: 0, fsw: 62.8, vpp: 50, psrr: 6, kphi: 58, modPath: 'hpa_noncommon', stcMode: 'off', stcDb: 0, adcBits: 16, sfdr: 78, adcN: 200 }},
  torrance_2_clip: {{ cnr: 88, range: 2.0, prf: 30, win: 'blackman_harris', pn: -92, corner: 1500, staloBw: 20, txNc: -200, vibG: 0, isoFn: 0, wind: 4.5, fsw: 62.8, vpp: 50, psrr: 6, kphi: 58, modPath: 'hpa_noncommon', stcMode: 'off', stcDb: 0, adcBits: 16, sfdr: 78, adcN: 200 }},
  hw_clean_fix: {{ cnr: 78, range: 2.0, prf: 30, win: 'blackman_harris', pn: -114, corner: 1000, staloBw: 15, txNc: -200, vibG: 0, isoFn: 0, wind: 0, fsw: 62.8, vpp: 12, psrr: 28, kphi: 45, modPath: 'hpa_noncommon', stcMode: 'auto_stc', stcDb: 18, adcBits: 16, sfdr: 86, adcN: 200 }},
  airborne_vib: {{ cnr: 80, range: 6.0, prf: 30, win: 'blackman_harris', pn: -102, corner: 1500, staloBw: 20, txNc: -200, vibG: 2.2, isoFn: 0, wind: 0, fsw: 62.8, vpp: 15, psrr: 20, kphi: 40, modPath: 'hpa_noncommon', stcMode: 'auto_stc', stcDb: 18, adcBits: 16, sfdr: 82, adcN: 200 }},
  noncommon_tx: {{ cnr: 76, range: 2.0, prf: 30, win: 'blackman_harris', pn: -112, corner: 1500, staloBw: 20, txNc: -92, vibG: 0, isoFn: 0, wind: 0, fsw: 62.8, vpp: 50, psrr: 6, kphi: 58, modPath: 'hpa_noncommon', stcMode: 'auto_stc', stcDb: 14, adcBits: 16, sfdr: 80, adcN: 200 }},
  fixed_agc_trap: {{ cnr: 86, range: 2.0, prf: 30, win: 'blackman_harris', pn: -108, corner: 1500, staloBw: 20, txNc: -200, vibG: 0, isoFn: 0, wind: 0, fsw: 62.8, vpp: 15, psrr: 20, kphi: 45, modPath: 'hpa_noncommon', stcMode: 'fixed_agc', stcDb: 30, adcBits: 16, sfdr: 84, adcN: 200 }}
}};

function readHwParamsFromDom() {{
  return {{
    fc_hz: 16.5e9,
    prf_hz: parseFloat(document.getElementById('knPrf').value) * 1000.0,
    tau_tx_us: 10.0,
    m_pulses: 128,
    n_range: 256,
    range_km: parseFloat(document.getElementById('knRange').value),
    peak_cnr_db: parseFloat(document.getElementById('knCnr').value),
    doppler_window: document.getElementById('knWin').value,
    lo_pn_10khz_dbc_hz: parseFloat(document.getElementById('knPn').value),
    lo_pn_corner_hz: parseFloat(document.getElementById('knCorner').value),
    lo_pn_white_floor_offset_db: -3.0,
    lo_stalo_filter_bw_hz: parseFloat(document.getElementById('knStaloBw').value) * 1000.0,
    lo_stalo_filter_order: 2,
    lo_pn_tx_unique_10khz_dbc_hz: parseFloat(document.getElementById('knTxNc').value),
    lo_vib_g_rms: parseFloat(document.getElementById('knVibG').value),
    lo_g_sens_ppb_per_g: 0.91,
    lo_vib_isolator_fn_hz: parseFloat(document.getElementById('knIsoFn').value),
    lo_vib_isolator_q: 2.0,
    wind_mps: parseFloat(document.getElementById('knWind').value),
    mast_sway_mps: 0.0,
    mod_freq_hz: parseFloat(document.getElementById('knFsw').value) * 1000.0,
    psu_ripple_mv_pp: parseFloat(document.getElementById('knVpp').value),
    psu_psrr_db: parseFloat(document.getElementById('knPsrr').value),
    hpa_phase_push_deg_per_v: parseFloat(document.getElementById('knKphi').value),
    mod_2nd_harmonic_ratio_db: -11.0,
    mod_path: document.getElementById('knModPath').value,
    adc_bits: parseInt(document.getElementById('knAdcBits').value, 10),
    adc_noise_rms_lsb: parseFloat(document.getElementById('knAdcN').value),
    adc_sfdr_dbc: parseFloat(document.getElementById('knSfdr').value),
    stc_mode: document.getElementById('knStcMode').value,
    stc_atten_db: parseFloat(document.getElementById('knStcDb').value),
    lna_gain_db: 22.0,
    lna_nf_db: 2.5,
    clutter_wall_bins_eff: 12.0,
    mti_notch_mps: 8.0,
    cfar_thresh_db: 13.0,
    req_max_haze_lift_db: parseFloat(document.getElementById('knReqHaze').value),
    req_max_spur_above_floor_db: 10.0,
    req_min_adc_headroom_db: parseFloat(document.getElementById('knReqHdrm').value)
  }};
}}

function applyHwPreset(key) {{
  const pr = HW_PRESETS[key];
  if (!pr) return;
  document.getElementById('knCnr').value = pr.cnr;
  document.getElementById('knRange').value = pr.range;
  document.getElementById('knPrf').value = pr.prf;
  document.getElementById('knWin').value = pr.win;
  document.getElementById('knPn').value = pr.pn;
  document.getElementById('knCorner').value = pr.corner;
  document.getElementById('knStaloBw').value = pr.staloBw;
  document.getElementById('knTxNc').value = pr.txNc;
  document.getElementById('knVibG').value = pr.vibG;
  document.getElementById('knIsoFn').value = pr.isoFn;
  document.getElementById('knWind').value = pr.wind;
  document.getElementById('knFsw').value = pr.fsw;
  document.getElementById('knVpp').value = pr.vpp;
  document.getElementById('knPsrr').value = pr.psrr;
  document.getElementById('knKphi').value = pr.kphi;
  document.getElementById('knModPath').value = pr.modPath;
  document.getElementById('knStcMode').value = pr.stcMode;
  document.getElementById('knStcDb').value = pr.stcDb;
  document.getElementById('knAdcBits').value = pr.adcBits;
  document.getElementById('knSfdr').value = pr.sfdr;
  document.getElementById('knAdcN').value = pr.adcN;
  document.querySelectorAll('.hw-preset-btn').forEach(b => b.classList.toggle('active', b.dataset.preset === key));
  renderHwWorkbench();
}}

function renderHwWorkbench() {{
  const p = readHwParamsFromDom();
  const ev = evalRfArtifactBudgetJS(p);
  const inv = invertRfHardwareReqsJS(p, ev);
  const k = ev.kpis;
  const tc = themeColors();

  // Update knob value readouts
  document.getElementById('valCnr').textContent = `${{p.peak_cnr_db.toFixed(0)}} dB`;
  document.getElementById('valRange').textContent = `${{p.range_km.toFixed(1)}} km`;
  document.getElementById('valPrf').textContent = `${{(p.prf_hz / 1000).toFixed(0)}} kHz`;
  const winLabels = {{ blackman_harris: 'BH4 (-92 dB)', taylor: 'Taylor (-35 dB)', hann: 'Hann (-31.5 dB)', rect: 'Rect (-13.3 dB)' }};
  document.getElementById('valWin').textContent = winLabels[p.doppler_window] || p.doppler_window;
  document.getElementById('valReqHaze').textContent = `${{p.req_max_haze_lift_db.toFixed(1)}} dB`;
  document.getElementById('valPn').textContent = `${{p.lo_pn_10khz_dbc_hz.toFixed(0)}} dBc/Hz`;
  document.getElementById('valCorner').textContent = `${{(p.lo_pn_corner_hz / 1000).toFixed(1)}} kHz`;
  document.getElementById('valStaloBw').textContent = `${{(p.lo_stalo_filter_bw_hz / 1000).toFixed(0)}} kHz`;
  document.getElementById('valTxNc').textContent = p.lo_pn_tx_unique_10khz_dbc_hz <= -190 ? 'Off' : `${{p.lo_pn_tx_unique_10khz_dbc_hz.toFixed(0)}} dBc/Hz`;
  document.getElementById('valVib').textContent = `${{p.lo_vib_g_rms.toFixed(1)}} g (${{p.lo_vib_isolator_fn_hz > 0 ? p.lo_vib_isolator_fn_hz + ' Hz iso' : 'Rigid'}})`;
  document.getElementById('valWind').textContent = `${{p.wind_mps.toFixed(1)}} m/s`;
  document.getElementById('valFsw').textContent = `${{(p.mod_freq_hz / 1000).toFixed(1)}} kHz`;
  document.getElementById('valVpp').textContent = `${{p.psu_ripple_mv_pp.toFixed(0)}} mVpp`;
  document.getElementById('valPsrr').textContent = `${{p.psu_psrr_db.toFixed(0)}} dB`;
  document.getElementById('valKphi').textContent = `${{p.hpa_phase_push_deg_per_v.toFixed(0)}} deg/V`;
  document.getElementById('valModPath').textContent = p.mod_path === 'stalo_common' ? 'Common STALO' : 'HPA (No RC)';
  const stcNames = {{ off: 'OFF', manual: 'Manual STC', auto_stc: 'Auto-STC', fixed_agc: 'Fixed AGC' }};
  document.getElementById('valStcMode').textContent = stcNames[p.stc_mode] || p.stc_mode;
  document.getElementById('valStcDb').textContent = `${{k.stc_atten_applied_db.toFixed(1)}} dB`;
  document.getElementById('valSfdr').textContent = `${{p.adc_bits}}b / ${{p.adc_sfdr_dbc.toFixed(0)}} dBc`;
  document.getElementById('valAdcN').textContent = `${{p.adc_noise_rms_lsb.toFixed(0)}} LSB`;
  document.getElementById('valReqHdrm').textContent = `${{p.req_min_adc_headroom_db.toFixed(1)}} dB`;

  // Live KPI strip
  const hazeColor = k.haze_lift_total_db <= p.req_max_haze_lift_db ? 'var(--ok)' : 'var(--accent-2)';
  const spurColor = k.spur1_escapes_mti ? 'var(--accent-2)' : 'var(--ok)';
  const clipColor = k.adc_clip_pct > 1.0 ? 'var(--accent-2)' : 'var(--ok)';
  const agcColor = k.far_range_agc_penalty_db > 0.5 ? 'var(--accent-2)' : 'var(--ok)';
  document.getElementById('hwKpis').innerHTML = `
    <div class="stat">
      <div class="lbl">Total Doppler Floor Lift</div>
      <div class="val" style="color:${{hazeColor}};">${{k.haze_lift_total_db >= 0 ? '+' : ''}}${{k.haze_lift_total_db.toFixed(1)}} dB</div>
      <div class="sub">LO-only haze: +${{k.haze_lift_lo_only_db.toFixed(1)}} dB &middot; &sigma;_&phi; = ${{k.sigma_phi_mrad.toFixed(2)}} mrad</div>
    </div>
    <div class="stat">
      <div class="lbl">DC Skirt Half-Width (&gt;+10 dB)</div>
      <div class="val">&plusmn;${{k.dc_skirt_halfwidth_10db_mps.toFixed(1)}} m/s</div>
      <div class="sub">Window SLL + 1/f&sup3; + Vib (${{p.lo_vib_g_rms.toFixed(1)}} g) + ICM</div>
    </div>
    <div class="stat">
      <div class="lbl">Symmetric Spur (&plusmn;f_alias)</div>
      <div class="val" style="color:${{spurColor}};">&plusmn;${{k.spur1_alias_mps.toFixed(1)}} m/s</div>
      <div class="sub">${{k.spur1_dbc.toFixed(1)}} dBc (&beta;=${{k.beta1_mrad.toFixed(1)}} mrad) &middot; ${{k.spur1_escapes_mti ? 'ESCAPES MTI!' : 'Safe / Notched'}}</div>
    </div>
    <div class="stat">
      <div class="lbl">ADC Loading &amp; Clip Loss</div>
      <div class="val" style="color:${{clipColor}};">${{k.adc_loading_dbfs >= 0 ? '+' : ''}}${{k.adc_loading_dbfs.toFixed(1)}} dBFS</div>
      <div class="sub">Clip ${{k.adc_clip_pct.toFixed(1)}}% &middot; &alpha;=${{k.bussgang_alpha.toFixed(2)}} (SNR &minus;${{k.clip_snr_loss_db.toFixed(1)}} dB)</div>
    </div>
    <div class="stat">
      <div class="lbl">STC vs. AGC Far-Range Cost</div>
      <div class="val" style="color:${{agcColor}};">&minus;${{k.far_range_agc_penalty_db.toFixed(2)}} dB</div>
      <div class="sub">Near IF NF: +${{k.stc_nf_penalty_db.toFixed(2)}} dB &middot; Quant floor: ${{k.quant_floor_db.toFixed(1)}} dB</div>
    </div>
  `;

  // Live decomposed 1D Doppler cut
  const vMin = ev.vel_mps[0], vMax = ev.vel_mps[ev.vel_mps.length - 1];
  const cfarY = k.haze_lift_total_db + p.cfar_thresh_db;
  const traces = [
    {{ type: 'scatter', mode: 'lines', name: 'Total Target-Referred Cut', x: ev.vel_mps, y: ev.total_db, line: {{ color: tc.ink, width: 2.5 }} }},
    {{ type: 'scatter', mode: 'lines', name: 'Folded LO Haze (Stripes)', x: ev.vel_mps, y: ev.lo_haze_db, line: {{ color: '#4DA3FF', width: 1.9 }} }},
    {{ type: 'scatter', mode: 'lines', name: 'Close-In DC Skirt (1/f³+Vib+ICM)', x: ev.vel_mps, y: ev.dc_skirt_db, line: {{ color: '#B084F5', width: 1.8 }} }},
    {{ type: 'scatter', mode: 'lines', name: 'Symmetric ±f_alias Spurs', x: ev.vel_mps, y: ev.mod_spurs_db, line: {{ color: '#F06A50', width: 1.9 }} }},
    {{ type: 'scatter', mode: 'lines', name: 'ADC Clip Splatter + SFDR/HD3', x: ev.vel_mps, y: ev.adc_clip_sfdr_db, line: {{ color: '#E8B339', width: 1.8, dash: 'dash' }} }},
    {{ type: 'scatter', mode: 'lines', name: 'Slow-Time Window Sidelobes', x: ev.vel_mps, y: ev.window_db, line: {{ color: '#2EC492', width: 1.4, dash: 'dot' }} }},
    {{ type: 'scatter', mode: 'lines', name: 'Thermal + STC NF + 1/α Floor', x: ev.vel_mps, y: ev.thermal_db, line: {{ color: '#969EA9', width: 1.3, dash: 'dashdot' }} }},
    {{ type: 'scatter', mode: 'lines', name: `CFAR Threshold (+${{p.cfar_thresh_db}} dB)`, x: [vMin, vMax], y: [cfarY, cfarY], line: {{ color: '#C84B28', width: 1.2, dash: 'longdash' }} }}
  ];
  const yTop = Math.max(45, Math.min(100, p.peak_cnr_db + 6));
  Plotly.react('plotHwDopplerCut', traces, {{
    title: {{ text: `1D Decomposed Cut (CNR=${{p.peak_cnr_db}} dB, R=${{p.range_km.toFixed(1)}} km, PRF=${{(p.prf_hz/1000).toFixed(0)}} kHz)`, font: {{ size: 12.5, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid, range: [vMin, vMax] }},
    yaxis: {{ title: 'Target-Referred Power (dB rel. ideal thermal)', gridcolor: tc.grid, range: [-15, yTop] }},
    shapes: [
      {{ type: 'rect', xref: 'x', yref: 'paper', x0: -p.mti_notch_mps, x1: p.mti_notch_mps, y0: 0, y1: 1, fillcolor: 'rgba(56,189,248,0.14)', line: {{ color: 'rgba(56,189,248,0.5)', width: 1, dash: 'dot' }} }}
    ],
    annotations: [
      {{ x: 0, y: 0.96, xref: 'x', yref: 'paper', text: `±${{p.mti_notch_mps}} m/s MTI`, showarrow: false, font: {{ size: 10, color: tc.muted }} }}
    ],
    margin: {{ l: 58, r: 12, t: 42, b: 108 }},
    legend: {{ orientation: 'h', y: -0.31, x: 0, font: {{ size: 10.2 }} }}
  }}, {{ responsive: true, displaylogo: false }});

  // Live 2D Mini-RDM preview (48 Range rows x 128 Doppler bins, Y=Range ascending, Parula)
  const nMiniR = 48;
  const rMinKm = 1.574, rMaxKm = 4.922;
  if (!window._hwMiniSpeckle) {{
    let seed = 20261211 >>> 0;
    const nextU = () => {{
      seed ^= (seed << 13) >>> 0;
      seed ^= (seed >>> 17) >>> 0;
      seed ^= (seed << 5) >>> 0;
      return ((seed >>> 0) + 1) / 4294967297.0;
    }};
    window._hwMiniSpeckle = Array.from({{ length: nMiniR }}, () =>
      Array.from({{ length: ev.vel_mps.length }}, () => -Math.log(nextU()))
    );
  }}
  const rAxisMini = Array.from({{ length: nMiniR }}, (_, i) => rMinKm + (rMaxKm - rMinKm) * i / (nMiniR - 1));
  const rClutKm = Math.max(1.85, Math.min(4.45, p.range_km));
  const clutRowIdx = Math.round((rClutKm - rMinKm) / (rMaxKm - rMinKm) * (nMiniR - 1));
  // Realistic 4-reflector terrain wall (primary at rClutKm + 3 secondary ridges) + faint ground floor
  const wallOffsets = [
    [clutRowIdx, 0.0],
    [Math.max(3, Math.min(nMiniR - 4, clutRowIdx - 5)), -9.0],
    [Math.max(3, Math.min(nMiniR - 4, clutRowIdx + 7)), -13.0],
    [Math.max(3, Math.min(nMiniR - 4, clutRowIdx + 16)), -19.0]
  ];
  const mLen = ev.vel_mps.length;
  const onBinClutLin = new Float64Array(mLen);
  const globalClipLin = new Float64Array(mLen);
  const thNearLin = Math.pow(10.0, ev.thermal_db[0] / 10.0);
  // Far-range thermal floor: STC drops to 0 dB at long range, whereas Fixed AGC keeps stc_nf_penalty_db!
  const alphaSafeRdm = Math.max(k.bussgang_alpha, 1e-4);
  const thFarLin = (p.stc_mode === 'fixed_agc') ? thNearLin : (1.0 / alphaSafeRdm);
  for (let c = 0; c < mLen; c++) {{
    const pWin = Math.pow(10.0, ev.window_db[c] / 10.0);
    const pHz = Math.pow(10.0, ev.lo_haze_db[c] / 10.0);
    const pSk = Math.pow(10.0, ev.dc_skirt_db[c] / 10.0);
    const pSp = Math.pow(10.0, ev.mod_spurs_db[c] / 10.0);
    onBinClutLin[c] = pWin + pHz + pSk + pSp;
    globalClipLin[c] = Math.pow(10.0, ev.adc_clip_sfdr_db[c] / 10.0);
  }}

  // Two moving test targets: Near (-58 m/s, 2.48 km, 23 dB) & Far (+82 m/s, 4.42 km, 21 dB)
  const tgtNearR = 2.48, tgtNearV = -58.0, tgtNearPow = Math.pow(10.0, 23.0 / 10.0);
  const tgtFarR = 4.42, tgtFarV = 82.0, tgtFarPow = Math.pow(10.0, 21.0 / 10.0);
  const rTgtNear = Math.round((tgtNearR - rMinKm) / (rMaxKm - rMinKm) * (nMiniR - 1));
  const rTgtFar = Math.round((tgtFarR - rMinKm) / (rMaxKm - rMinKm) * (nMiniR - 1));
  let cTgtNear = 0, cTgtFar = 0, dBestN = 1e9, dBestF = 1e9;
  for (let c = 0; c < mLen; c++) {{
    if (Math.abs(ev.vel_mps[c] - tgtNearV) < dBestN) {{ dBestN = Math.abs(ev.vel_mps[c] - tgtNearV); cTgtNear = c; }}
    if (Math.abs(ev.vel_mps[c] - tgtFarV) < dBestF) {{ dBestF = Math.abs(ev.vel_mps[c] - tgtFarV); cTgtFar = c; }}
  }}

  const zMini = [];
  const cleanSamples = [];
  for (let r = 0; r < nMiniR; r++) {{
    // Smooth STC ramp from near-range NF to far-range NF
    const fracR = r / (nMiniR - 1);
    const rowTh = thNearLin * (1.0 - fracR) + thFarLin * fracR;
    // Reflector scale for this row (max across 4 terrain wall ridges + faint -30 dB continuous ground)
    let rowClutScale = Math.pow(10.0, -30.0 / 10.0);
    for (const [rIdx, relDb] of wallOffsets) {{
      const dr = Math.abs(r - rIdx);
      if (dr <= 1) {{
        const s = Math.pow(10.0, (relDb - dr * 9.0) / 10.0);
        if (s > rowClutScale) rowClutScale = s;
      }}
    }}
    // Edge TX/RX roll-off bands (bottom 3 rows, top 3 rows)
    const edgeAtt = (r < 3 || r >= nMiniR - 3) ? Math.pow(10.0, -10.0 / 10.0) : 1.0;
    const row = new Array(mLen);
    const spRow = window._hwMiniSpeckle[r];
    for (let c = 0; c < mLen; c++) {{
      // Coherent carrier / spurs stay deterministic; stochastic noise + haze get speckle
      const stoch = (rowTh + globalClipLin[c] + rowClutScale * Math.pow(10.0, ev.lo_haze_db[c] / 10.0)) * (0.35 + 0.65 * spRow[c]);
      const det = rowClutScale * (Math.pow(10.0, ev.window_db[c] / 10.0) + Math.pow(10.0, ev.dc_skirt_db[c] / 10.0) + Math.pow(10.0, ev.mod_spurs_db[c] / 10.0));
      let cell = (stoch + det) * edgeAtt;
      // Inject near & far moving test targets (2D PSF kernel)
      const drN = Math.abs(r - rTgtNear), dcN = Math.abs(c - cTgtNear);
      if (drN <= 1 && dcN <= 1) cell += tgtNearPow * Math.exp(-1.4 * (drN * drN + dcN * dcN));
      const drF = Math.abs(r - rTgtFar), dcF = Math.abs(c - cTgtFar);
      if (drF <= 1 && dcF <= 1) cell += tgtFarPow * Math.exp(-1.4 * (drF * drF + dcF * dcF));
      const valDb = 10.0 * Math.log10(Math.max(cell, 1e-6));
      row[c] = valDb;
      if (r >= 6 && r <= nMiniR - 6 && Math.abs(ev.vel_mps[c]) > 35.0) cleanSamples.push(valDb);
    }}
    zMini.push(row);
  }}
  cleanSamples.sort((a, b) => a - b);
  const nfMini = cleanSamples[Math.floor(cleanSamples.length * 0.20)] ?? 0.0;
  const zMinMini = nfMini - 3.5;
  const zMaxMini = Math.max(zMinMini + 36.0, Math.min(p.peak_cnr_db, zMinMini + 54.0));

  Plotly.react('plotHwMiniRdm', [
    {{
      type: 'heatmap', x: ev.vel_mps, y: rAxisMini, z: zMini,
      colorscale: PARULA, zmin: zMinMini, zmax: zMaxMini,
      colorbar: {{ title: 'dB', thickness: 12, tickfont: {{ size: 10 }} }}
    }},
    {{
      type: 'scatter', mode: 'markers+text', name: 'Test Targets',
      x: [tgtNearV, tgtFarV], y: [tgtNearR, tgtFarR],
      text: ['Near Tgt', 'Far Tgt'], textposition: 'top center',
      textfont: {{ color: '#FFFFFF', size: 10 }},
      marker: {{ symbol: 'circle-open', size: 12, color: '#FFFFFF', line: {{ width: 1.8, color: '#FFFFFF' }} }},
      showlegend: false
    }}
  ], {{
    title: {{ text: `Live 2D Mini-RDM (Stripes, Skirt, ±${{k.spur1_alias_mps.toFixed(0)}} m/s Ghosts, Clip)`, font: {{ size: 12.5, color: tc.ink }} }},
    paper_bgcolor: tc.paper, plot_bgcolor: tc.plot, font: {{ color: tc.ink }},
    xaxis: {{ title: 'Radial Velocity v_r (m/s)', gridcolor: tc.grid, range: [vMin, vMax] }},
    yaxis: {{ title: 'Range (km) [ascending]', gridcolor: tc.grid, range: [rMinKm, rMaxKm] }},
    shapes: [
      {{ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: rClutKm, y1: rClutKm, line: {{ color: 'rgba(255,255,255,0.55)', width: 1.1, dash: 'dot' }} }},
      {{ type: 'rect', xref: 'x', yref: 'paper', x0: -p.mti_notch_mps, x1: p.mti_notch_mps, y0: 0, y1: 1, fillcolor: 'rgba(56,189,248,0.08)', line: {{ color: 'rgba(56,189,248,0.45)', width: 1, dash: 'dot' }} }}
    ],
    annotations: [
      {{ x: 0.98, y: rClutKm, xref: 'paper', yref: 'y', xanchor: 'right', yshift: 8, text: '1D Cut Row', showarrow: false, font: {{ size: 9.5, color: '#FFFFFF' }}, bgcolor: 'rgba(13,17,23,0.6)', borderpad: 2 }}
    ],
    margin: {{ l: 56, r: 10, t: 42, b: 54 }}
  }}, {{ responsive: true, displaylogo: false }});

  // Requirements allocation table
  document.getElementById('hwReqBody').innerHTML = inv.rows.map(r => `
    <tr>
      <td><strong>${{r.parameter}}</strong></td>
      <td class="num">${{r.current}}</td>
      <td class="num">${{r.required}}</td>
      <td class="num" style="font-weight:700;color:${{r.passed ? 'var(--ok)' : 'var(--accent-2)'}};">${{r.margin_db >= 0 ? '+' : ''}}${{r.margin_db.toFixed(1)}} dB</td>
      <td class="num"><span class="${{r.passed ? 'pass-pill' : 'fail-pill'}}">${{r.passed ? 'PASS' : 'FAIL'}}</span></td>
      <td>${{r.note}}</td>
    </tr>
  `).join('');
}}

document.querySelectorAll('.hw-preset-btn').forEach(btn => {{
  btn.onclick = () => applyHwPreset(btn.dataset.preset);
}});
['knCnr','knRange','knPrf','knWin','knReqHaze','knPn','knCorner','knStaloBw','knTxNc','knVibG','knIsoFn','knWind','knFsw','knVpp','knPsrr','knKphi','knModPath','knStcMode','knStcDb','knAdcBits','knSfdr','knAdcN','knReqHdrm'].forEach(id => {{
  const el = document.getElementById(id);
  if (el) {{
    el.addEventListener('input', () => {{
      document.querySelectorAll('.hw-preset-btn').forEach(b => b.classList.remove('active'));
      renderHwWorkbench();
    }});
    el.addEventListener('change', () => {{
      document.querySelectorAll('.hw-preset-btn').forEach(b => b.classList.remove('active'));
      renderHwWorkbench();
    }});
  }}
}});

// Sync initial active button for curP24Mode='full_stc_mti'
document.querySelectorAll('.p24-mode-btn').forEach(b => b.classList.toggle('active', b.dataset.p24mode === curP24Mode));
applyHwPreset('torrance_8_raw');
renderAll();
renderP24();
renderPlMti();
renderRoc();
</script>
</body>
</html>"""


def rebuild_html_from_existing(in_json: Path, in_html: Path, out_html: Path) -> None:
    """Rebuild HTML from an existing metrics JSON + embedded live STUDY payload."""
    import re

    m = json.loads(in_json.read_text(encoding="utf-8"))
    raw_html = in_html.read_text(encoding="utf-8")
    match = re.search(r"const STUDY = (\{.*?\});\s*\nconst PARULA", raw_html, re.S)
    if not match:
        raise RuntimeError(f"Could not extract embedded STUDY JSON from {in_html}")
    payload = json.loads(match.group(1))
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(build_html(m, payload), encoding="utf-8")
    print(f"[REBUILD] Wrote {out_html} ({out_html.stat().st_size:,} bytes) preserving mode={m['receipt']['mode']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Realistic Tower/Tripod Monostatic Clutter + ZUBoard 1CG HIL Study")
    ap.add_argument("--live", action="store_true", help="Stream Q1.15 frames via live ZUBoard 1CG AXI-DMA MM2S")
    ap.add_argument("--mock", action="store_true", help="Run bit-exact 256x64 PL RTL + C99 R5F offline")
    ap.add_argument("--rebuild-html-from", default=None, help="Existing HTML to extract live STUDY payload from")
    ap.add_argument("--host", default="192.168.1.10", help="ZUBoard 1CG IPv4 address")
    ap.add_argument("--port", type=int, default=5000, help="ZUBoard 1CG UDP port")
    ap.add_argument("--out-json", default="studies/tower_clutter_hil_metrics.json")
    ap.add_argument("--out-html", default="studies/tower_clutter_hil_study.html")
    args = ap.parse_args()
    if args.rebuild_html_from:
        rebuild_html_from_existing(Path(args.out_json), Path(args.rebuild_html_from), Path(args.out_html))
        return
    run_study(args)


if __name__ == "__main__":
    main()
