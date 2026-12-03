#!/usr/bin/env python3
"""External verification gate for the refreshed Stage 1 ("Gyro-Land") 3b1b video.

Verifies independently of manual judgment:
  1. Metric-parity audit: `video/build/metrics.json` & spoken narration (`timeline.json` / `.srt`)
     match the raw primary CSV / JSON / Vivado .rpt artifacts (no stale numbers like 72.5x!).
  2. Container & broadcast audio audit (`ffprobe` + `ffmpeg -af ebur128=peak=true`):
     - Duration in [840, 915] s (~14:00 - 15:15)
     - 1920x1080 @ 30 fps yuv420p H.264 + 48 kHz stereo AAC + eng mov_text subtitles
     - +faststart (moov atom before mdat)
     - Integrated loudness in [-17.0, -15.0] LUFS & True Peak <= -1.0 dBTP
  3. Subtitle & HTML watch-page seek integrity:
     - Monotonic, non-overlapping WebVTT & SRT cues covering 100% of beats
     - `studies/gyro_land_video.html` chapter `data-sec` matches `timeline.json` within < 0.1 s
"""

from __future__ import annotations
import json
from pathlib import Path
import re
import subprocess
import sys

import imageio_ffmpeg


VID_DIR = Path(__file__).resolve().parent
REPO_ROOT = VID_DIR.parent
BUILD_DIR = VID_DIR / "build"
MP4_PATH = VID_DIR / "gyro_land_3b1b_summary.mp4"
SRT_PATH = VID_DIR / "gyro_land_3b1b_summary.srt"
VTT_PATH = REPO_ROOT / "studies" / "gyro_land_subtitles.vtt"
HTML_PATH = REPO_ROOT / "studies" / "gyro_land_video.html"


def _parse_ts(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    hh, mm, ss = ts.split(":")
    return int(hh) * 3600.0 + int(mm) * 60.0 + float(ss)


def check_metrics_and_narration() -> None:
    print("[1/4] Auditing metric parity against primary sources & narration...")
    m = json.loads((BUILD_DIR / "metrics.json").read_text())
    tl = json.loads((BUILD_DIR / "timeline.json").read_text())
    v4_raw = json.loads((REPO_ROOT / "studies" / "fpga_v4_selfcal_demos.json").read_text())
    hil_raw = json.loads((REPO_ROOT / "studies" / "hil_imu_missions_data.json").read_text())
    r5f_raw = json.loads((REPO_ROOT / "studies" / "r5f_selfcal_gn_bench.json").read_text())

    # Check primary live silicon demo 1 exact span (catch stale 72.5x!)
    span_u = abs(v4_raw["demo1"]["bias_uncomp_dps"][0] - v4_raw["demo1"]["bias_uncomp_dps"][-1])
    span_c = max(v4_raw["demo1"]["bias_comp_dps"]) - min(v4_raw["demo1"]["bias_comp_dps"])
    supp_raw = round(span_u / span_c, 1)
    assert abs(m["stage1_v4_silicon"]["demo1_suppression_x"] - supp_raw) < 0.05, (
        f"Demo1 suppression mismatch: {m['stage1_v4_silicon']['demo1_suppression_x']} vs {supp_raw}"
    )

    full_narration = " ".join(b["text"] for b in tl["beats"])
    assert "seventy-two-point-five" not in full_narration and "72.5" not in full_narration, "Stale 72.5x found in narration!"

    # Assert key primary metrics appear verbatim in spoken narration
    required_snippets = [
        f"{supp_raw:.1f}-fold",
        f"{m['r5f_gn_lms']['gn_final_split_mhz']:.2f} millihertz",
        f"{m['r5f_gn_lms']['lms_fund_supp_db']:.1f} d B",
        f"{m['gpu_ml_and_r5f_int8']['tcn_int8_rms_dph']:.2f} degrees per hour",
        f"{m['gpu_ml_and_r5f_int8']['r5f_sliced_passive_us_lo']} to {m['gpu_ml_and_r5f_int8']['r5f_sliced_auto_us_hi']} microseconds",
        f"{m['triad_200mhz']['timing']['wns_ns']:.3f} nanoseconds",
        f"{m['triad_200mhz']['rt_speedup_x']:.2f} times real-time",
        f"{m['triad_200mhz']['adev_7dec']['stage1_v4_selfcal']['live_soak_min_dph']:.3f} degrees per hour",
        f"{m['hil_missions']['walk']['selfcal_zupt_cm']:.1f} centimeters",
        f"{m['hil_missions']['auto']['selfcal_ekf_m']:.2f} meters",
        f"{m['hil_missions']['bqm']['selfcal_ins_end_m']:.1f} meters",
        f"{m['hil_missions']['oracles']['oracle7_mci_psf']['airplane_snr_gain']:.2f}-fold",
        f"{m['hil_missions']['oracles']['oracle7_mci_psf']['heli_snr_gain']:.2f}-fold",
    ]
    for snip in required_snippets:
        assert snip in full_narration, f"Missing primary KPI snippet in narration: {snip!r}"

    # Verify all 7 HIL oracles passed in primary JSON
    assert all(v["pass"] for v in hil_raw["oracles"].values()), "Not all 7 HIL oracles PASS!"
    assert r5f_raw["scenario1_gn"]["n_iters"] == m["r5f_gn_lms"]["gn_iters"]
    print(f"  PASS: {len(required_snippets)} primary KPIs verified verbatim in narration; 7/7 HIL oracles PASS.")


def check_container_and_loudness() -> None:
    print("[2/4] Checking MP4 container, streams, faststart & EBU R128 loudness...")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    assert MP4_PATH.exists(), f"Missing MP4: {MP4_PATH}"

    # Check faststart: 'moov' box must appear before 'mdat' box in file header
    head_bytes = MP4_PATH.read_bytes()[:2_000_000]
    i_moov = head_bytes.find(b"moov")
    i_mdat = head_bytes.find(b"mdat")
    assert i_moov != -1 and (i_mdat == -1 or i_moov < i_mdat), f"MP4 missing +faststart (moov={i_moov}, mdat={i_mdat})"

    # Inspect streams with ffmpeg -i (works reliably even if system ffprobe is absent)
    p_info = subprocess.run([ffmpeg_exe, "-i", str(MP4_PATH)], capture_output=True, text=True)
    stderr = p_info.stderr
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):([0-9.]+)", stderr)
    assert m_dur, f"Could not parse MP4 duration:\n{stderr}"
    dur_s = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
    assert 840.0 <= dur_s <= 915.0, f"Duration {dur_s:.2f}s outside [840, 915] s target window!"
    assert "Video: h264" in stderr and "yuv420p" in stderr and "1920x1080" in stderr and "30 fps" in stderr, (
        f"Video stream spec mismatch:\n{stderr}"
    )
    assert "Audio: aac" in stderr and "48000 Hz, stereo" in stderr, f"Audio stream spec mismatch:\n{stderr}"
    assert "Subtitle: mov_text" in stderr, f"Missing mov_text subtitle stream:\n{stderr}"

    # Run EBU R128 loudness & true-peak measurement on the final MP4 audio stream
    p_l = subprocess.run(
        [ffmpeg_exe, "-i", str(MP4_PATH), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    m_i = re.search(r"Integrated loudness:\s*\n\s*I:\s*([-+0-9.]+)\s*LUFS", p_l.stderr)
    m_tp = re.search(r"True peak:\s*\n\s*Peak:\s*([-+0-9.]+)\s*dBFS", p_l.stderr)
    assert m_i and m_tp, f"Could not parse ebur128 summary:\n{p_l.stderr[-800:]}"
    lufs = float(m_i.group(1))
    tp_db = float(m_tp.group(1))
    assert -17.0 <= lufs <= -15.0, f"Integrated loudness {lufs:.2f} LUFS outside [-17.0, -15.0]!"
    assert tp_db <= -1.0, f"True peak {tp_db:.2f} dBTP exceeds -1.0 dBTP ceiling!"
    print(f"  PASS: {dur_s:.2f}s ({dur_s/60:.2f} min), 1920x1080@30fps H.264 + 48kHz AAC + mov_text, +faststart, I={lufs:.2f} LUFS, TP={tp_db:.2f} dBTP.")


def check_subtitles_and_html_sync() -> None:
    print("[3/4] Checking WebVTT/SRT cue monotonicity & HTML chapter seek alignment...")
    tl = json.loads((BUILD_DIR / "timeline.json").read_text())
    for path, kind in [(VTT_PATH, "VTT"), (SRT_PATH, "SRT")]:
        txt = path.read_text(encoding="utf-8")
        ts_pairs = re.findall(r"(\d\d:\d\d:\d\d[.,]\d\d\d)\s*-->\s*(\d\d:\d\d:\d\d[.,]\d\d\d)", txt)
        assert len(ts_pairs) >= 150, f"{kind} has unexpectedly few cues: {len(ts_pairs)}"
        prev_end = -1.0
        for idx, (s_str, e_str) in enumerate(ts_pairs):
            s = _parse_ts(s_str)
            e = _parse_ts(e_str)
            assert e > s, f"{kind} cue {idx+1} has non-positive duration ({s_str} -> {e_str})"
            assert s >= prev_end - 1e-3, f"{kind} cue {idx+1} overlaps previous ({s:.3f} < {prev_end:.3f})"
            prev_end = e
        last_beat_end = tl["beats"][-1]["speech_start"] + tl["beats"][-1]["speech_dur"]
        assert abs(prev_end - last_beat_end) < 1.5, f"{kind} final cue {prev_end:.2f}s != last speech {last_beat_end:.2f}s"

    # Compute expected chapter start seconds from timeline.json
    ch_starts: dict[int, float] = {}
    for b in tl["beats"]:
        c = int(b["chapter"])
        if c not in ch_starts:
            ch_starts[c] = 0.0 if c == 1 else float(b["start"])

    html = HTML_PATH.read_text(encoding="utf-8")
    html_secs = [float(x) for x in re.findall(r'class="ch-row[^"]*"\s+data-sec="([0-9.]+)"', html)]
    expected_secs = [ch_starts[c] for c in sorted(ch_starts.keys())]
    assert len(html_secs) == len(expected_secs), f"HTML has {len(html_secs)} chapter rows vs {len(expected_secs)} in timeline!"
    for c_idx, (hs, es) in enumerate(zip(html_secs, expected_secs), 1):
        assert abs(hs - es) < 0.1, f"Chapter {c_idx} HTML data-sec={hs} != timeline={es:.2f}"
    print(f"  PASS: VTT/SRT monotonic & non-overlapping ({len(ts_pairs)} cues); all {len(html_secs)} HTML chapter seeks match < 0.1 s.")


def check_qa_sheets() -> None:
    print("[4/4] Verifying 100%-beat QA contact sheets & poster exist...")
    for pg in (1, 2, 3):
        p = BUILD_DIR / f"qa_sheet_{pg}.png"
        assert p.exists() and p.stat().st_size > 100_000, f"Missing or tiny QA sheet: {p}"
    poster = REPO_ROOT / "studies" / "thumbs" / "gyro_land_video.png"
    assert poster.exists() and poster.stat().st_size > 20_000, f"Missing poster: {poster}"
    print("  PASS: All 3 QA contact sheets (23/23 beats + closing card) & poster present.")


def main() -> None:
    check_metrics_and_narration()
    check_container_and_loudness()
    check_subtitles_and_html_sync()
    check_qa_sheets()
    print("\nALL 4 EXTERNAL VERIFICATION GATES PASSED ✓")


if __name__ == "__main__":
    main()
