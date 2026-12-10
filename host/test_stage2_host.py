"""Verification suite for ZUBoard 1CG Stage 2 Radar Host Client, GUI & Sign-Off Study.

Tests:
  1. Stage 0/1 backwards compatibility of `host/zuboard_client.py`.
  2. Exact binary ABI parity of `parse_track_mailbox` / `pack_track_mailbox` against
     `sw/common/radar_track_mailbox.h` cross-checked via C99 compiler `sizeof`/`offsetof`.
  3. Seqlock & magic error handling (torn read, odd seq, invalid magic, short buffer).
  4. End-to-end C99 `radar_tracker_core.c` + `zu1cg_split_kalmannet.c` -> 640-byte mailbox
     -> `ZUBoardClient.read_radar_tracks()` integration.
  5. `configure_radar_targets`, `capture_radar_rdm`, and `pop_cfar_mailbox` helpers.
  6. `host/radar_ppi_gui.py --mock --headless-snapshot <out.png>` headless rendering.
  7. `host/run_stage2_radar_hw.py --mock` benchmark, metrics provenance, HTML hygiene,
     and `node --check` validation of inline Plotly JavaScript.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.r5f_tracker_bridge import HostR5FRadarTracker, query_c_abi_offsets
from host.radar_ppi_gui import build_arg_parser as gui_arg_parser, run_gui
from host.run_stage2_radar_hw import build_arg_parser as hw_arg_parser, run_benchmark
from host.zuboard_client import (
    CMD_TRACK_READ,
    RADAR_CTRL_WIN_DOPPLER,
    RADAR_CTRL_WIN_RANGE,
    RADAR_MAX_TRACKS,
    RADAR_STATUS_DET_EMPTY,
    RADAR_TRACK_MAILBOX_BYTES,
    RADAR_TRACK_MAILBOX_MAGIC,
    RADAR_TRACK_MAILBOX_VERSION,
    RADAR_TRACK_SLOT_BYTES,
    RADAR_TRK_COASTING,
    RADAR_TRK_CONFIRMED,
    RADAR_TRK_FREE,
    RADAR_TRK_TENTATIVE,
    REG_RADAR_CFAR_CFG,
    REG_RADAR_CTRL,
    REG_RADAR_ECHO_CLUT_TGT,
    REG_RADAR_ECHO_NOISE_CFG,
    REG_RADAR_ECHO_SEED,
    REG_RADAR_TGT0_AMP,
    REG_RADAR_TGT0_PHASE_D,
    REG_RADAR_TGT0_PHASE_R,
    REG_RADAR_VERSION,
    REG_VERSION,
    STAGE2_VERSION,
    RadarTrackMailbox,
    RadarTrackSlot,
    ZUBoardClient,
    pack_track_mailbox,
    parse_track_mailbox,
    unpack_radar_track_mailbox,
)
from model.radar_sim_model import RadarPhysics, TargetSpec


def test_stage0_stage1_backwards_compatibility() -> None:
    """Ensure Stage 0/1 ZUBoardClient API remains 100% intact."""
    client = ZUBoardClient(mock=True)
    assert client.reg_read(REG_VERSION) == 0x5A550001
    assert client.reg_read(REG_RADAR_VERSION) == STAGE2_VERSION
    assert CMD_TRACK_READ == 0x06

    ftw = client.set_nco_freq(1_000_000.0)
    assert ftw > 0
    iq = client.capture_iq(512)
    assert iq.shape == (512,)
    assert np.iscomplexobj(iq)
    assert np.max(np.abs(iq)) > 30_000.0

    words = client.capture_words(32)
    assert words.shape == (32,) and words.dtype == np.int32
    assert client.dma_tx_load(np.arange(16, dtype=np.uint32)) == 16
    rx = client.dma_stream(np.arange(16, dtype=np.uint32), 24)
    assert rx.shape == (24,)


def test_c99_mailbox_abi_sizeof_and_offsets() -> None:
    """Cross-check Python struct layout against actual C99 compiler offsets of radar_track_mailbox.h."""
    abi = query_c_abi_offsets()
    assert abi["sizeof_mailbox"] == RADAR_TRACK_MAILBOX_BYTES == 640
    assert abi["sizeof_slot"] == RADAR_TRACK_SLOT_BYTES == 64
    assert abi["off_magic"] == 0x000
    assert abi["off_seq_begin"] == 0x008
    assert abi["off_grid_info"] == 0x010
    assert abi["off_knet_step_us"] == 0x028
    assert abi["off_tracks"] == 0x040
    assert abi["off_seq_end"] == 0x240
    assert abi["off_knet_calls"] == 0x24C
    assert abi["slot_off_status"] == 0x04
    assert abi["slot_off_range_m"] == 0x08
    assert abi["slot_off_ref_range_m"] == 0x10
    assert abi["slot_off_k_gain_r"] == 0x28
    assert abi["slot_off_last_range_bin"] == 0x30
    assert abi["slot_off_k_los_r_q12"] == 0x34
    assert abi["slot_off_range_q10"] == 0x38


def test_parse_and_pack_track_mailbox_roundtrip_and_validation() -> None:
    """Verify exact 640-byte pack/unpack round-trip and strict seqlock/magic validation."""
    slots = [RadarTrackSlot() for _ in range(RADAR_MAX_TRACKS)]
    slots[0] = RadarTrackSlot(
        track_id=7,
        status=RADAR_TRK_CONFIRMED,
        hits=14,
        misses=0,
        age=15,
        range_m=2345.5,
        vel_mps=-64.25,
        ref_range_m=2344.0,
        ref_vel_mps=-64.0,
        meas_range_m=2346.0,
        meas_vel_mps=-65.0,
        snr_db=31.5,
        innov_norm=0.42,
        k_gain_r=0.38,
        k_gain_v=0.22,
        last_range_bin=120,
        last_doppler_bin=12,
        k_los_r_q12=1556,
        k_los_v_q12=-901,
        range_q10=int(round(2345.5 * 1024)),
        vel_q10=int(round(-64.25 * 1024)),
    )
    slots[3] = RadarTrackSlot(
        track_id=9,
        status=RADAR_TRK_COASTING,
        hits=6,
        misses=3,
        age=9,
        range_m=3810.25,
        vel_mps=28.5,
        ref_range_m=3811.0,
        ref_vel_mps=28.25,
        meas_range_m=3750.0,
        meas_vel_mps=28.0,
        snr_db=18.25,
        innov_norm=1.15,
        k_gain_r=0.0,
        k_gain_v=0.0,
        last_range_bin=195,
        last_doppler_bin=58,
        k_los_r_q12=0,
        k_los_v_q12=0,
        range_q10=int(round(3810.25 * 1024)),
        vel_q10=int(round(28.5 * 1024)),
    )

    mb_in = RadarTrackMailbox(
        magic=RADAR_TRACK_MAILBOX_MAGIC,
        version=RADAR_TRACK_MAILBOX_VERSION,
        seq_begin=42,
        cpi_count=21,
        grid_info=(256 << 16) | 64,
        pl_status=0x00020004,
        det_raw_count=4,
        det_clust_count=2,
        num_active=2,
        num_confirmed=2,
        knet_step_us=19,
        cpi_exec_us=84,
        max_cpi_exec_us=112,
        knet_step_ticks=1900,
        total_cpi_proc=21,
        tracks=slots,
        seq_end=42,
        cpi_dropped=0,
        fifo_overflows=0,
        knet_calls=20,
    )
    raw = pack_track_mailbox(mb_in)
    assert len(raw) == 640

    mb_out = parse_track_mailbox(raw, strict=True)
    assert mb_out.magic == RADAR_TRACK_MAILBOX_MAGIC
    assert mb_out.n_range == 256 and mb_out.m_pulses == 64
    assert mb_out.seq_begin == mb_out.seq_end == 42
    assert len(mb_out.active_tracks) == 2
    assert mb_out.tracks[0].track_id == 7
    assert mb_out.tracks[0].status_name == "CONFIRMED"
    assert mb_out.tracks[0].range_m == pytest.approx(2345.5, abs=1e-4)
    assert mb_out.tracks[0].vel_mps == pytest.approx(-64.25, abs=1e-4)
    assert mb_out.tracks[0].k_los_v_q12 == -901
    assert mb_out.tracks[0].vel_q10 == int(round(-64.25 * 1024))
    assert mb_out.tracks[3].status == RADAR_TRK_COASTING
    assert mb_out.tracks[1].status == RADAR_TRK_FREE

    # Compat dict unpacker agrees
    mb_dict = unpack_radar_track_mailbox(raw)
    assert mb_dict["seqlock_valid"] is True
    assert len(mb_dict["active_tracks"]) == 2

    # Error checks: bad magic, torn seqlock, odd seqlock, truncated payload
    bad_magic = struct.pack("<I", 0xDEADBEEF) + raw[4:]
    with pytest.raises(ValueError, match="magic"):
        parse_track_mailbox(bad_magic, strict=True)

    torn = raw[:8] + struct.pack("<I", 44) + raw[12:]
    with pytest.raises(ValueError, match="Torn"):
        parse_track_mailbox(torn, strict=True)

    odd = raw[:8] + struct.pack("<I", 43) + raw[12:576] + struct.pack("<I", 43) + raw[580:]
    with pytest.raises(ValueError, match="odd"):
        parse_track_mailbox(odd, strict=True)

    with pytest.raises(ValueError, match="too short"):
        parse_track_mailbox(raw[:100], strict=True)


def test_c99_r5f_tracker_to_client_binary_pipeline() -> None:
    """Feed detections through real C99 radar_tracker_core.c and unpack via ZUBoardClient."""
    tracker = HostR5FRadarTracker(n_range=256, m_pulses=64)
    client = ZUBoardClient(mock=True)
    phys = RadarPhysics()

    r0_m, v0_mps, dt_s = 1800.0, 50.0, 0.10
    mb_last: RadarTrackMailbox | None = None
    for cpi in range(1, 8):
        r_m = r0_m + v0_mps * (cpi - 1) * dt_s
        rb = int(round(phys.range_m_to_bin(r_m, 256)))
        db = int(round(phys.vel_mps_to_doppler_bin(v0_mps, 64))) % 64
        _, raw_mb = tracker.step(
            cpi,
            [{"range_bin": rb, "doppler_bin": db, "cut_power": 850_000, "noise_est": 500}],
            dt_s,
        )
        client.set_mock_track_mailbox(raw_mb)
        mb_last = client.read_radar_tracks(strict=True)

    assert mb_last is not None
    assert mb_last.cpi_count == 7
    assert mb_last.num_confirmed == 1
    assert mb_last.knet_calls >= 6
    trk = mb_last.confirmed_tracks[0]
    assert abs(trk.range_m - (r0_m + v0_mps * 6 * dt_s)) < 25.0
    assert abs(trk.vel_mps - v0_mps) < 5.0
    assert math.isfinite(trk.k_gain_r) and math.isfinite(trk.k_gain_v)
    assert abs(trk.range_q10 / 1024.0 - trk.range_m) < 0.01


def test_c99_r5f_step_latency_budget() -> None:
    """Performance gate: real C99 R5F Split-KalmanNet + GNN tracker step time on 4 targets."""
    import os
    import time

    tracker = HostR5FRadarTracker(n_range=256, m_pulses=64)
    dets = [
        {"range_bin": 40, "doppler_bin": 6, "cut_power": 900_000, "noise_est": 500},
        {"range_bin": 95, "doppler_bin": 58, "cut_power": 820_000, "noise_est": 500},
        {"range_bin": 150, "doppler_bin": 14, "cut_power": 760_000, "noise_est": 500},
        {"range_bin": 210, "doppler_bin": 52, "cut_power": 710_000, "noise_est": 500},
    ]
    # Warm up 10 CPIs, then time 100 CPIs
    for cpi in range(1, 11):
        tracker.step(cpi, dets, 0.05)

    times_us: list[float] = []
    for cpi in range(11, 111):
        t0 = time.perf_counter()
        tracker.step(cpi, dets, 0.05)
        times_us.append((time.perf_counter() - t0) * 1e6)

    times_us.sort()
    median_us = times_us[len(times_us) // 2]
    budget_us = 2000.0 if os.environ.get("CI") else 500.0
    assert median_us < budget_us, f"C99 R5F tracker median step {median_us:.1f} us >= {budget_us:.0f} us budget"


def test_c99_r5f_mti_clutter_notch_api() -> None:
    """Verify HostR5FRadarTracker.set_mti_notch(mps) rejects zero-Doppler clutter hits."""
    dets = [
        {"range_bin": 90, "doppler_bin": 10, "cut_power": 800_000, "noise_est": 500},  # moving (~-51.7 m/s)
        {"range_bin": 140, "doppler_bin": 0, "cut_power": 900_000, "noise_est": 500},  # stationary clutter (0 m/s)
        {"range_bin": 180, "doppler_bin": 1, "cut_power": 850_000, "noise_est": 500},  # near-zero clutter (-5.17 m/s)
    ]

    trk_off = HostR5FRadarTracker(n_range=256, m_pulses=64)
    trk_off.set_mti_notch(0.0)
    mb_off = None
    for cpi in range(1, 6):
        mb_off, _ = trk_off.step(cpi, dets, 0.10)
    assert mb_off is not None
    assert mb_off.num_confirmed == 3
    assert trk_off.clutter_notched_count == 0

    trk_on = HostR5FRadarTracker(n_range=256, m_pulses=64)
    trk_on.set_mti_notch(8.0)
    mb_on = None
    for cpi in range(1, 6):
        mb_on, _ = trk_on.step(cpi, dets, 0.10)
    assert mb_on is not None
    assert mb_on.num_confirmed == 1
    assert trk_on.clutter_notched_count == 10
    assert abs(mb_on.confirmed_tracks[0].vel_mps) > 40.0


def test_stage2_register_and_fifo_helpers() -> None:
    """Verify configure_radar_targets, capture_radar_rdm, and pop_cfar_mailbox in mock mode."""
    client = ZUBoardClient(mock=True)
    targets = [
        TargetSpec(range_bin=48.0, doppler_bin=10.0, amp_q15=6000, enable=True),
        TargetSpec(range_bin=120.0, doppler_bin=52.0, amp_q15=5000, enable=True),
    ]
    ctrl = client.configure_radar_targets(
        targets,
        n_range=256,
        m_pulses=64,
        noise_amp=400,
        clutter_amp=250,
        cfar_alpha_q8=3200,
        prng_seed=0x12345678,
        win_range_en=True,
        win_doppler_en=True,
    )
    assert ctrl == (RADAR_CTRL_WIN_RANGE | RADAR_CTRL_WIN_DOPPLER)
    assert client.reg_read(REG_RADAR_CTRL) == ctrl
    assert client.reg_read(REG_RADAR_CFAR_CFG) == 3200
    assert client.reg_read(REG_RADAR_ECHO_NOISE_CFG) == 400
    assert client.reg_read(REG_RADAR_ECHO_CLUT_TGT) == (250 | (0b0011 << 16))
    assert client.reg_read(REG_RADAR_TGT0_PHASE_R) == RadarPhysics.bin_to_phase_inc_u32(48.0, 256)
    assert client.reg_read(REG_RADAR_TGT0_PHASE_D) == RadarPhysics.bin_to_phase_inc_u32(10.0, 64)
    assert client.reg_read(REG_RADAR_TGT0_AMP) == 6000
    assert client.reg_read(REG_RADAR_ECHO_SEED) == 0x12345678

    mock_rdm = np.full((256, 64), 100, dtype=np.uint32)
    mock_rdm[48, 10] = 900_000
    mock_dets = [{"cpi_id": 1, "range_bin": 48, "doppler_bin": 10, "cut_power": 900_000, "noise_est": 100}]
    client.set_mock_radar_frame(mock_rdm, mock_dets)

    cap = client.capture_radar_rdm()
    assert cap.shape == (256, 64) and cap.dtype == np.uint32
    assert int(cap[48, 10]) == 900_000

    popped = client.pop_cfar_mailbox()
    assert len(popped) == 1 and popped[0]["range_bin"] == 48 and popped[0]["doppler_bin"] == 10
    assert client.pop_cfar_mailbox() == []
    assert (client.reg_read(0x80) & RADAR_STATUS_DET_EMPTY) != 0


def test_radar_ppi_gui_headless_snapshot(tmp_path: Path) -> None:
    """Verify `host/radar_ppi_gui.py --mock --headless-snapshot` renders valid PNG with IMM tracks & P(CA)."""
    out_png = tmp_path / "radar_gui_check.png"
    args = gui_arg_parser().parse_args(
        ["--mock", "--frames", "18", "--dt-s", "0.08", "--headless-snapshot", str(out_png)]
    )
    summary = run_gui(args)
    assert out_png.exists()
    data = out_png.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 50_000
    assert summary["cpi_count"] == 18
    assert summary["num_confirmed"] >= 4
    assert summary["knet_calls"] > 20
    assert summary["imm_calls"] > 20
    assert summary["max_p_ca"] > 0.55


@pytest.mark.skipif(
    not Path("/gemini/gpu-dsp-ml-lab/out/zu1cg_tbd_2p1d/zu1cg_tbd_2p1d.c").is_file(),
    reason="requires local gpu-dsp-ml-lab TBD C99 export outside this repo",
)
def test_run_stage2_radar_hw_and_study_html(tmp_path: Path) -> None:
    """Verify `run_stage2_radar_hw.py --mock`, metrics.json provenance, and HTML JS syntax."""
    out_json = tmp_path / "metrics.json"
    out_html = tmp_path / "study.html"
    args = hw_arg_parser().parse_args(["--mock", "--out-json", str(out_json), "--out-html", str(out_html)])
    metrics = run_benchmark(args)

    assert out_json.exists() and out_html.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["receipt"]["mode"] == "mock"
    assert loaded["falsification_checks"]["null_noise_control"]["passed"] is True
    assert loaded["falsification_checks"]["c99_mailbox_abi"]["sizeof_mailbox"] == 640

    # All scenarios must pass with 0 ID swaps and coherent seqlocks
    for key in ("nominal_4target", "crossing_coast_drop", "low_snr_clutter", "low_snr_clutter_mti_off", "high_g_maneuver"):
        sc = loaded["scenarios"][key]
        assert sc["id_swaps"] == 0, f"{key} had {sc['id_swaps']} ID swaps"
        assert sc["custody_ratio"] >= 0.95, f"{key} custody too low: {sc['custody_ratio']}"
        assert sc["seqlock_all_coherent"] is True
        assert sc["fifo_overflows"] == 0
        assert sc["mean_rdm_complex_sqnr_db"] >= 34.0

    # Scenario 4 High-G Maneuver: Split-KalmanNet adapts K_v and beats CV-KF & CA-KF on Vel RMSE;
    # Bare-metal C99 IMM-CV/CA comes directly off the 192-byte IMM mailbox (zero host shadow)
    s4 = loaded["scenarios"]["high_g_maneuver"]
    assert s4["knet_vel_rmse_mps"] < 0.5 * s4["cv_vel_rmse_mps"]
    assert s4["knet_vel_rmse_mps"] < s4["ca_vel_rmse_mps"]
    assert s4["imm_vel_rmse_mps"] < 0.5 * s4["cv_vel_rmse_mps"]
    assert s4["knet_mean_kv_maneuver"] > 2.0 * s4["knet_mean_kv_cv"]
    assert s4["imm_mean_p_ca_maneuver"] > 0.65 and s4["imm_mean_p_ca_cv"] < 0.35

    # Bare-metal C99 R5F TTC latency instrumentation (100 MHz ticks) for all 3 on-R5F filters
    s1 = loaded["scenarios"]["nominal_4target"]
    assert s1["r5f_mean_knet_active_us"] > 0.0
    assert s1["r5f_mean_imm_active_us"] > 0.0
    assert s1["r5f_mean_cv_active_us"] > 0.0

    # Scenario 5 Sub-CFAR Neural Fusion Ablation (CFAR-only 0% vs. 8-CPI tbd_2p1d_0 neural fusion)
    s5 = loaded["scenarios"]["sub_cfar_tbd_fusion"]
    assert s5["id_swaps"] == 0
    assert s5["max_false_confirmed_tracks"] == 0
    assert s5["seqlock_all_coherent"] is True
    assert s5["fifo_overflows"] == 0
    s5_abl = s5["sub_cfar_ablation"]
    assert s5_abl["weak_cfar_only_custody_pct"] == 0.0
    assert s5_abl["weak_tracker_custody_pct"] >= 80.0
    assert s5_abl["tbd_fusion_actions"] >= 2

    # Scenario 3 MTI ablation: MTI OFF confirms 5 clutter tracks vs. MTI ON (8.0 m/s) -> 0 clutter tracks
    s3_off = loaded["scenarios"]["low_snr_clutter_mti_off"]
    s3_on = loaded["scenarios"]["low_snr_clutter"]
    assert s3_off["mti_notch_mps"] == 0.0
    assert s3_off["max_clutter_false_tracks"] == 5
    assert s3_off["clutter_notched_total"] == 0
    assert s3_on["mti_notch_mps"] == 8.0
    assert s3_on["max_clutter_false_tracks"] == 0
    assert s3_on["clutter_notched_total"] >= 100
    assert s3_on["custody_ratio"] == 1.0

    # Scenario 2 coast/drop check (Vanish-C active 1..22 -> coasts 5 CPIs -> dropped at CPI 28)
    s2 = loaded["scenarios"]["crossing_coast_drop"]
    assert s2["vanish_coast_cpis"] == 5
    assert s2["vanish_dropped_cpi"] == 28

    # Check both freshly generated HTML and committed studies/stage2_radar_soc_study.html
    study_paths = [out_html]
    canonical_html = REPO_ROOT / "studies" / "stage2_radar_soc_study.html"
    if canonical_html.exists():
        study_paths.append(canonical_html)

    for html_path in study_paths:
        html = html_path.read_text(encoding="utf-8")
        assert "cdn.plot.ly/plotly-2.35.2.min.js" in html
        assert "const PARULA" in html
        assert "scatter3d" in html
        assert "Bird's-Eye XY" in html
        assert "Range (km)" in html
        assert "zmin: rdm.zmin_rel_db" in html
        for forbidden in ("TODO", "FIXME", "TBD", "placeholder", "NaN", "undefined"):
            assert forbidden not in html, f"Forbidden token '{forbidden}' in {html_path}"

        scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S)
        assert len(scripts) == 1
        js_file = tmp_path / f"{html_path.stem}.js"
        js_file.write_text(scripts[0], encoding="utf-8")
        chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"node --check failed on {html_path}: {chk.stderr}"


def test_radar_live_web_nomti_high_dr_toggle_and_js(tmp_path: Path) -> None:
    """Verify radar_live_web.py MTI vs. No-MTI High-DR + Branch A toggle on Torrance clutter and HTML JS syntax."""
    import time

    from host.radar_live_web import INDEX_HTML, LiveRadarSession, build_arg_parser as web_arg_parser

    # 1. Verify embedded JS in host/web/radar_live.html passes node --check and exposes new controls
    for token in ("selClutterMode", "selPmNotch", "dwMdv", "badgeClutter"):
        assert token in INDEX_HTML, f"Missing UI control/HUD element '{token}' in radar_live.html"
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", INDEX_HTML, flags=re.S)
    assert len(scripts) == 1
    js_file = tmp_path / "radar_live.js"
    js_file.write_text(scripts[0], encoding="utf-8")
    chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"node --check failed on radar_live.html: {chk.stderr}"

    # 2. Live session toggle check on Torrance 8 deg urban clutter (mock mode)
    args = web_arg_parser().parse_args(
        ["--mock", "--site", "torrance_rooftop", "--el", "8.0", "--m-pulses", "1024", "--interval-ms", "80"]
    )
    session = LiveRadarSession(args)
    try:
        def _wait_frame(min_rev: int) -> dict:
            for _ in range(100):
                body = session.get_latest_json()
                data = json.loads(body.decode("utf-8"))
                if data.get("seq", 0) > 0 and data.get("cfg_rev", 0) >= min_rev:
                    return data
                time.sleep(0.05)
            raise AssertionError(f"Timed out waiting for frame with cfg_rev >= {min_rev}")

        st_mti = session.update_config({"clutter_mode": "mti_3pulse", "pm_spur_notch": False})
        fr_mti = _wait_frame(st_mti["cfg_rev"])
        cm_mti = fr_mti["clutter_mitigation"]
        assert fr_mti["cfg"]["pl_mti"] is True
        assert fr_mti["cfg"]["doppler_win"] == "taylor"
        assert cm_mti["mask_aware_cfar"] is False
        assert cm_mti["mdv_mps"] > 20.0

        st_nomti = session.update_config({"clutter_mode": "nomti_high_dr", "pm_spur_notch": True})
        fr_nomti = _wait_frame(st_nomti["cfg_rev"])
        cm_nomti = fr_nomti["clutter_mitigation"]
        assert fr_nomti["cfg"]["pl_mti"] is False
        assert fr_nomti["cfg"]["doppler_win"] == "blackman_harris"
        assert cm_nomti["mask_aware_cfar"] is True
        assert cm_nomti["window_psl_db"] <= -91.5
        assert cm_nomti["pm_notch_engaged"] is True
        assert cm_nomti["spur_suppression_db"] > 25.0
        assert cm_nomti["mdv_mps"] < 0.35 * cm_mti["mdv_mps"]
    finally:
        session.close()
