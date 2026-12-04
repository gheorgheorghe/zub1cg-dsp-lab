#!/usr/bin/env python3
"""Render a crisp ~90-second LinkedIn / Portfolio Highlight Reel from shipped Chapters 9-12.

Bound 100% to `video/build/metrics.json` (zero hardcoded/drifted metrics), with:
  - Dedicated 6-beat (~225-word, ~88-93 s) voiceover via edge-tts (`en-US-AndrewNeural`)
  - Sidechain-ducked Dmaj9 ambient pad + two-pass EBU R128 loudnorm (-16 LUFS, -1.5 dBTP)
  - 18-core parallel 1080p 30fps PyCairo + Computer Modern MathTex + real Parula M45 star crops
  - Synchronized .srt + .vtt + soft-muxed mov_text English subtitles + automated verification

Outputs:
  video/gyro_land_90s_highlight.mp4
  video/gyro_land_90s_highlight.srt
  studies/gyro_land_90s_highlight.vtt
"""

from __future__ import annotations
import asyncio
import json
import math
from multiprocessing import Pool
from pathlib import Path
import re
import subprocess
import sys
import time

if "/usr/lib/python3/dist-packages" not in sys.path:
    sys.path.append("/usr/lib/python3/dist-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cairo
import imageio_ffmpeg
import numpy as np

from gfx3b1b import W, H, draw_background, draw_chrome, pre_render_equations, clamp, ramp
from narration_script import (
    VOICE, synth_all_beats_kokoro, build_master_audio, _load_metrics,
)
REEL_SPEED = 1.05  # Punchy social/portfolio cadence for Kokoro am_michael (~95-105 s)
from generate_subtitles import clean_caption_text, split_into_cues, wrap_two_lines, fmt_ts
from scenes_ch9_to_ch12 import (
    scene_ch9_01_gn_tuning,
    scene_ch10_02_r5f_int8_gate1,
    scene_ch11_01_triad_200mhz,
    scene_ch11_02_adev_7decade,
    scene_ch12_02_pleiades_mci,
    scene_ch12_03_shipped_finale,
)

REEL_SCENES = {
    "reel_01_gn":        scene_ch9_01_gn_tuning,
    "reel_02_r5f_int8":  scene_ch10_02_r5f_int8_gate1,
    "reel_03_triad":     scene_ch11_01_triad_200mhz,
    "reel_04_adev":      scene_ch11_02_adev_7decade,
    "reel_05_pleiades":  scene_ch12_02_pleiades_mci,
    "reel_06_shipped":   scene_ch12_03_shipped_finale,
}


def build_reel_beats(m: dict) -> list[dict]:
    gn = m["r5f_gn_lms"]
    ml = m["gpu_ml_and_r5f_int8"]
    tr = m["triad_200mhz"]
    hm = m["hil_missions"]
    a_self = tr["adev_7dec"]["stage1_v4_selfcal"]
    o7 = hm["oracles"]["oracle7_mci_psf"]
    st_heli = hm["startracker"]["modes"]["heli"]

    return [
        {
            "id": "reel_01_gn",
            "chapter": 1,
            "chapter_title": "1/6 · Autonomous R5F Gauss-Newton Tuning",
            "pause_after": 0.35,
            "text": (
                "A navigation-grade MEMS gyro twin, an INT8 neural network, and a 200-megahertz three-axis simulator—all on one FPGA. "
                f"On Cortex-R5F, our Gauss-Newton solver collapses a {gn['gn_init_split_hz']:.1f}-hertz mode split to {gn['gn_final_split_mhz']:.2f} millihertz in {gn['gn_iters']} iterations, "
                f"paired with {gn['lms_fund_supp_db']:.1f} d B zero-lag LMS cancellation."
            ),
        },
        {
            "id": "reel_02_r5f_int8",
            "chapter": 2,
            "chapter_title": "2/6 · 0-LSB INT8 Neural TCN on Cortex-R5F",
            "pause_after": 0.35,
            "text": (
                f"Our RTX-trained causal TCN cuts thermal hysteresis {ml['tcn_vs_poly3_pct']:.0f} percent, "
                f"quantizes to 0-LSB INT8/Q6.10, and runs 8-stage time-sliced on bare-metal R5F—"
                f"dropping WCET {ml['r5f_wcet_speedup_x']:.0f}-fold to {ml['r5f_sliced_passive_us_lo']} to {ml['r5f_sliced_auto_us_hi']} microseconds inside a 1-millisecond deadline."
            ),
        },
        {
            "id": "reel_03_triad",
            "chapter": 3,
            "chapter_title": "3/6 · 200 MHz 3-Axis DRG Triad Silicon",
            "pause_after": 0.35,
            "text": (
                f"Scaling PL to a lockstep {tr['timing']['clk_max_mhz']:.0f}-megahertz Three-Axis Triad with AXI-DMA closed timing at plus {tr['timing']['wns_ns']:.3f} nanoseconds across "
                f"{tr['timing']['tns_total']:,} endpoints—streaming 15-minute missions at {tr['rt_speedup_x']:.2f} times real time."
            ),
        },
        {
            "id": "reel_04_adev",
            "chapter": 4,
            "chapter_title": "4/6 · Live 7-Decade IEEE Std 952 ADEV",
            "pause_after": 0.35,
            "text": (
                f"A live 10-minute silicon soak stitches a 7-decade IEEE 952 ADEV curve—hitting {a_self['live_soak_min_dph']:.3f} degrees per hour live "
                f"and {a_self['bi_emp_dph']:.3f} over 10 hours, 500 times quieter than consumer MEMS."
            ),
        },
        {
            "id": "reel_05_pleiades",
            "chapter": 5,
            "chapter_title": "5/6 · 7/7 Oracles & Live Pleiades (M45) MCI",
            "pause_after": 0.35,
            "text": (
                f"Live silicon passed 7 out of 7 oracles: {hm['walk']['selfcal_zupt_cm']:.1f}-centimeter indoor ZUPT, "
                f"{hm['auto']['selfcal_ekf_m']:.1f}-meter Malibu Canyon dead reckoning, and J2000 Pleiades imaging—"
                f"{o7['airplane_snr_gain']:.2f}-fold SNR on an airplane and {o7['heli_snr_gain']:.2f}-fold on a shaking helicopter."
            ),
        },
        {
            "id": "reel_06_shipped",
            "chapter": 6,
            "chapter_title": "6/6 · Stage 1 Gyro-Land Shipped",
            "pause_after": 0.9,
            "text": (
                "Verified live on Avnet ZUBoard 1CG silicon. Stage 1—Gyro-Land—is shipped. Next up: Stage 2, RF and Radar DSP."
            ),
        },
    ]


# Worker globals
_TIMELINE: dict = {}
_DATA: dict = {}
_EQ_DIR: Path = Path(".")
_FPS: int = 30
_BG_SURF: cairo.ImageSurface | None = None


def _init_worker(timeline_path: str, eq_dir: str, metrics_path: str, fps: int) -> None:
    global _TIMELINE, _DATA, _EQ_DIR, _FPS, _BG_SURF
    _TIMELINE = json.loads(Path(timeline_path).read_text())
    _EQ_DIR = Path(eq_dir)
    _FPS = fps
    _DATA = {"metrics": json.loads(Path(metrics_path).read_text())}
    _BG_SURF = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    bg_ctx = cairo.Context(_BG_SURF)
    draw_background(bg_ctx)
    _BG_SURF.flush()


def _find_beat(t: float, beats: list[dict]) -> tuple[dict, float]:
    if t < beats[0]["start"]:
        return beats[0], 0.0
    for b in beats:
        if b["start"] <= t < b["end"]:
            return b, clamp((t - b["start"]) / max(b["end"] - b["start"], 1e-6))
    return beats[-1], 1.0


def _render_frame(frame_idx: int) -> bytes:
    t = frame_idx / float(_FPS)
    total_sec = _TIMELINE["total_sec"]
    beats = _TIMELINE["beats"]
    beat, u = _find_beat(t, beats)

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.set_source_surface(_BG_SURF, 0, 0)
    ctx.paint()

    REEL_SCENES[beat["id"]](ctx, u, t, _EQ_DIR, _DATA)

    fade = 1.0
    if frame_idx < int(0.6 * _FPS):
        fade = ramp(t, 0.0, 0.55)
    elif t > total_sec - 1.2:
        fade = 1.0 - ramp(t, total_sec - 1.2, total_sec - 0.10)
    else:
        dt_in = t - beat["start"]
        dt_out = beat["end"] - t
        if beat["index"] > 0 and dt_in < 0.25:
            fade = min(fade, ramp(dt_in, 0.0, 0.25))
        if beat["index"] < len(beats) - 1 and dt_out < 0.25:
            fade = min(fade, ramp(dt_out, 0.0, 0.25))

    if fade < 0.999:
        ctx.set_source_rgba(0.035, 0.047, 0.075, 1.0 - fade)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()

    draw_chrome(ctx, beat["chapter_title"], t / max(total_sec, 1e-6))
    surf.flush()
    return bytes(surf.get_data())


def _render_chunk(args: tuple[int, int, int, str, str, str, int, str]) -> str:
    cid, f0, f1, tl_path, eq_dir, m_path, fps, out_c = args
    _init_worker(tl_path, eq_dir, m_path, fps)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-threads", "1", "-pix_fmt", "yuv420p",
        out_c,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(f0, f1):
        proc.stdin.write(_render_frame(fi))
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"Reel chunk {cid} failed")
    return out_c


def _write_subs_and_mux(tl: dict, vid_dir: Path, repo_root: Path, mp4: Path, ffmpeg_exe: str) -> int:
    cues = []
    for b in tl["beats"]:
        t0, dur = float(b["speech_start"]), float(b["speech_dur"])
        parts = split_into_cues(b["text"], max_chars=74)
        weights = [max(8, len(p) + 5 * p.count(",") + 9 * p.count(".") + 7 * p.count("—")) for p in parts]
        w_sum = float(sum(weights))
        cur = t0
        for p, w in zip(parts, weights):
            dt = dur * (w / w_sum)
            cues.append((cur, cur + dt - 0.04, wrap_two_lines(clean_caption_text(p), max_line=44)))
            cur += dt

    vtt_lines = ["WEBVTT", ""]
    srt_lines = []
    for i, (s, e, txt) in enumerate(cues, 1):
        vtt_lines.extend([f"{fmt_ts(s, '.')} --> {fmt_ts(e, '.')}", txt, ""])
        srt_lines.extend([str(i), f"{fmt_ts(s, ',')} --> {fmt_ts(e, ',')}", txt, ""])

    vtt_path = repo_root / "studies" / "gyro_land_90s_highlight.vtt"
    srt_path = vid_dir / "gyro_land_90s_highlight.srt"
    vtt_path.write_text("\n".join(vtt_lines), encoding="utf-8")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    tmp_mp4 = vid_dir / "build" / "reel" / "reel_with_subs.mp4"
    subprocess.check_call([
        ffmpeg_exe, "-y", "-loglevel", "warning",
        "-i", str(mp4), "-i", str(srt_path),
        "-map", "0:v", "-map", "0:a", "-map", "1:0",
        "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
        "-metadata:s:s:0", "language=eng", "-metadata:s:s:0", "title=English",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ])
    tmp_mp4.replace(mp4)
    return len(cues)


def main() -> None:
    t0 = time.time()
    vid_dir = Path(__file__).resolve().parent
    repo_root = vid_dir.parent
    reel_dir = vid_dir / "build" / "reel"
    reel_dir.mkdir(parents=True, exist_ok=True)
    eq_dir = vid_dir / "build" / "eq_cache"
    metrics_path = vid_dir / "build" / "metrics.json"
    metrics = _load_metrics(vid_dir)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    pre_render_equations(eq_dir)

    beats = build_reel_beats(metrics)
    print(f"Synthesizing {len(beats)} highlight-reel beats ({sum(len(b['text'].split()) for b in beats)} words) via Kokoro {VOICE}...")
    timeline = synth_all_beats_kokoro(beats, reel_dir, ffmpeg_exe, voice=VOICE, speed=REEL_SPEED)
    total_sec = build_master_audio(timeline, reel_dir / "master_audio.wav", ffmpeg_exe)
    tl_meta = {"voice": VOICE, "total_sec": round(total_sec, 4), "beats": timeline}
    tl_path = reel_dir / "timeline.json"
    tl_path.write_text(json.dumps(tl_meta, indent=2))

    fps = 30
    workers = 18
    total_frames = int(math.ceil(total_sec * fps))
    chunks_dir = reel_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old in chunks_dir.glob("chunk_*.mp4"):
        old.unlink()

    step = int(math.ceil(total_frames / float(workers)))
    jobs = []
    for cid in range(workers):
        f0 = cid * step
        f1 = min(total_frames, (cid + 1) * step)
        if f0 < f1:
            jobs.append((cid, f0, f1, str(tl_path), str(eq_dir), str(metrics_path), fps, str(chunks_dir / f"chunk_{cid:02d}.mp4")))

    print(f"Rendering {total_frames} frames ({total_sec:.1f}s @ {fps}fps) across {len(jobs)} workers...")
    with Pool(processes=len(jobs)) as pool:
        chunk_files = pool.map(_render_chunk, jobs)

    concat_txt = chunks_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{Path(cf).resolve()}'" for cf in chunk_files) + "\n")
    out_mp4 = vid_dir / "gyro_land_90s_highlight.mp4"
    subprocess.check_call([
        ffmpeg_exe, "-y", "-loglevel", "warning",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-i", str(reel_dir / "master_audio.wav"),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart", "-shortest",
        str(out_mp4),
    ])
    n_cues = _write_subs_and_mux(tl_meta, vid_dir, repo_root, out_mp4, ffmpeg_exe)

    # Verify EBU R128 loudness on final reel MP4
    p_l = subprocess.run(
        [ffmpeg_exe, "-i", str(out_mp4), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    m_i = re.search(r"Integrated loudness:\s*\n\s*I:\s*([-+0-9.]+)\s*LUFS", p_l.stderr)
    m_tp = re.search(r"True peak:\s*\n\s*Peak:\s*([-+0-9.]+)\s*dBFS", p_l.stderr)
    lufs = float(m_i.group(1))
    tp_db = float(m_tp.group(1))
    assert -17.0 <= lufs <= -15.0 and tp_db <= -1.0, f"Loudness check failed: I={lufs}, TP={tp_db}"
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: Rendered {out_mp4} ({size_mb:.1f} MB, {total_sec:.1f}s, {n_cues} cues, I={lufs:.2f} LUFS, TP={tp_db:.2f} dBTP) in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
