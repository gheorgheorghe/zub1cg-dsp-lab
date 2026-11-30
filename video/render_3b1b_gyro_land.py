#!/usr/bin/env python3
"""20-Core Parallel 1080p 30fps 3Blue1Brown-Style Renderer for Gyro-Land Summary Video.

Usage:
  # 1. Render fast visual QA contact sheet (9 key frames -> video/build/qa_sheet.png):
  .venv/bin/python video/render_3b1b_gyro_land.py --qa

  # 2. Render full 1080p 30fps H.264 + AAC MP4:
  .venv/bin/python video/render_3b1b_gyro_land.py
"""

from __future__ import annotations
import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path
import subprocess
import sys
import time

if "/usr/lib/python3/dist-packages" not in sys.path:
    sys.path.append("/usr/lib/python3/dist-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cairo
import imageio_ffmpeg
import numpy as np
from PIL import Image

from gfx3b1b import W, H, draw_background, draw_chrome, pre_render_equations, clamp, ramp
from scenes_ch1_to_ch5 import (
    scene_ch1_01_intro,
    scene_ch1_02_wineglass,
    scene_ch1_03_coriolis,
    scene_ch2_01_lockin,
    scene_ch2_02_pi_no_d,
    scene_ch2_03_four_loops,
    scene_ch3_01_zuboard,
    scene_ch3_02_fixed_point,
    scene_ch3_03_bugs,
    scene_ch4_01_quad_and_64,
    scene_ch4_02_ringdown_tumble,
    scene_ch5_01_selfcal_idea,
    scene_ch5_02_tob_fixes,
)
from scenes_ch6_to_ch9 import (
    scene_ch6_01_temp_problem,
    scene_ch6_02_bt_proxy,
    scene_ch6_03_sign_paradox,
    scene_ch7_01_singularity,
    scene_ch7_02_culprits,
    scene_ch8_01_dynamics_kick,
    scene_ch8_02_schmitt_and_prec,
    scene_ch9_01_rtl_closure,
    scene_ch9_02_live_demos_1_3,
    scene_ch9_03_adev_finale,
)

SCENE_MAP = {
    "ch1_01_intro":            scene_ch1_01_intro,
    "ch1_02_wineglass":        scene_ch1_02_wineglass,
    "ch1_03_coriolis":         scene_ch1_03_coriolis,
    "ch2_01_lockin":           scene_ch2_01_lockin,
    "ch2_02_pi_no_d":          scene_ch2_02_pi_no_d,
    "ch2_03_four_loops":       scene_ch2_03_four_loops,
    "ch3_01_zuboard":          scene_ch3_01_zuboard,
    "ch3_02_fixed_point":      scene_ch3_02_fixed_point,
    "ch3_03_bugs":             scene_ch3_03_bugs,
    "ch4_01_quad_and_64":      scene_ch4_01_quad_and_64,
    "ch4_02_ringdown_tumble":  scene_ch4_02_ringdown_tumble,
    "ch5_01_selfcal_idea":     scene_ch5_01_selfcal_idea,
    "ch5_02_tob_fixes":        scene_ch5_02_tob_fixes,
    "ch6_01_temp_problem":     scene_ch6_01_temp_problem,
    "ch6_02_bt_proxy":         scene_ch6_02_bt_proxy,
    "ch6_03_sign_paradox":     scene_ch6_03_sign_paradox,
    "ch7_01_singularity":      scene_ch7_01_singularity,
    "ch7_02_culprits":         scene_ch7_02_culprits,
    "ch8_01_dynamics_kick":    scene_ch8_01_dynamics_kick,
    "ch8_02_schmitt_and_prec": scene_ch8_02_schmitt_and_prec,
    "ch9_01_rtl_closure":      scene_ch9_01_rtl_closure,
    "ch9_02_live_demos_1_3":   scene_ch9_02_live_demos_1_3,
    "ch9_03_adev_finale":      scene_ch9_03_adev_finale,
}

# Worker globals (initialized once per process!)
_TIMELINE: dict = {}
_DATA: dict = {}
_EQ_DIR: Path = Path(".")
_FPS: int = 30
_BG_SURF: cairo.ImageSurface | None = None


def _init_worker(timeline_path: str, eq_dir: str, repo_root: str, fps: int) -> None:
    global _TIMELINE, _DATA, _EQ_DIR, _FPS, _BG_SURF
    _TIMELINE = json.loads(Path(timeline_path).read_text())
    _EQ_DIR = Path(eq_dir)
    _FPS = fps
    root = Path(repo_root)
    _DATA = {
        "selfcal": json.loads((root / "studies" / "selfcal_sim_data.json").read_text()),
        "fpga_v4": json.loads((root / "studies" / "fpga_v4_selfcal_demos.json").read_text()),
    }
    _BG_SURF = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    bg_ctx = cairo.Context(_BG_SURF)
    draw_background(bg_ctx)
    _BG_SURF.flush()


def _find_beat(t: float, beats: list[dict]) -> tuple[dict, float]:
    if t < beats[0]["start"]:
        return beats[0], 0.0
    for b in beats:
        if b["start"] <= t < b["end"]:
            u = clamp((t - b["start"]) / max(b["end"] - b["start"], 1e-6))
            return b, u
    return beats[-1], 1.0


def _render_single_frame_bgra(frame_idx: int) -> bytes:
    t = frame_idx / float(_FPS)
    total_sec = _TIMELINE["total_sec"]
    beats = _TIMELINE["beats"]
    beat, u = _find_beat(t, beats)

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    if _BG_SURF is not None:
        ctx.set_source_surface(_BG_SURF, 0, 0)
        ctx.paint()
    else:
        draw_background(ctx)

    fn = SCENE_MAP[beat["id"]]
    fn(ctx, u, t, _EQ_DIR, _DATA)

    # Smooth 0.45 s crossfade-to-black dip at beat boundaries (except very start/end)
    fade = 1.0
    if frame_idx < _FPS:
        fade = ramp(t, 0.0, 0.85)
    elif t > total_sec - 1.6:
        fade = 1.0 - ramp(t, total_sec - 1.6, total_sec - 0.15)
    else:
        dt_in = t - beat["start"]
        dt_out = beat["end"] - t
        if beat["index"] > 0 and dt_in < 0.35:
            fade = min(fade, ramp(dt_in, 0.0, 0.35))
        if beat["index"] < len(beats) - 1 and dt_out < 0.35:
            fade = min(fade, ramp(dt_out, 0.0, 0.35))

    if fade < 0.999:
        ctx.set_source_rgba(0.035, 0.047, 0.075, 1.0 - fade)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()

    draw_chrome(ctx, beat["chapter_title"], t / max(total_sec, 1e-6))
    surf.flush()
    return bytes(surf.get_data())


def _render_chunk_mp4(args: tuple[int, int, int, str, str, str, int, str]) -> str:
    """Render frames [f0, f1) directly into a lossless-fast intermediate H.264 chunk!"""
    chunk_id, f0, f1, timeline_path, eq_dir, repo_root, fps, out_chunk = args
    _init_worker(timeline_path, eq_dir, repo_root, fps)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-threads", "1",
        "-pix_fmt", "yuv420p",
        out_chunk,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(f0, f1):
        proc.stdin.write(_render_single_frame_bgra(fi))
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Chunk {chunk_id} ffmpeg failed with rc={rc}")
    print(f"  [chunk {chunk_id:02d}] done ({f1 - f0} frames)", flush=True)
    return out_chunk


def render_qa_sheet(timeline_path: Path, eq_dir: Path, repo_root: Path, out_png: Path) -> None:
    _init_worker(str(timeline_path), str(eq_dir), str(repo_root), 30)
    beats = _TIMELINE["beats"]
    # Pick 9 high-impact beats across the whole episode at u = 0.78!
    picks = [0, 3, 5, 6, 12, 15, 16, 19, 22]
    tiles = []
    for bi in picks:
        b = beats[bi]
        t_sample = b["start"] + 0.72 * (b["end"] - b["start"])
        fi = int(round(t_sample * 30))
        bgra = np.frombuffer(_render_single_frame_bgra(fi), dtype=np.uint8).reshape((H, W, 4))
        rgb = bgra[:, :, [2, 1, 0]]
        tiles.append(Image.fromarray(rgb).resize((640, 360), Image.Resampling.LANCZOS))

    sheet = Image.new("RGB", (640 * 3, 360 * 3))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % 3) * 640, (i // 3) * 360))
    sheet.save(str(out_png))
    print(f"QA Contact Sheet saved -> {out_png} ({sheet.size[0]}x{sheet.size[1]})")


def render_full_video(timeline_path: Path, eq_dir: Path, repo_root: Path, out_mp4: Path, fps: int = 30, workers: int = 18) -> None:
    t0 = time.time()
    meta = json.loads(timeline_path.read_text())
    total_sec = meta["total_sec"]
    total_frames = int(math.ceil(total_sec * fps))
    chunks_dir = timeline_path.parent / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Split frames cleanly across `workers` parallel ffmpeg chunk encoders!
    n_chunks = workers
    step = int(math.ceil(total_frames / float(n_chunks)))
    jobs = []
    for cid in range(n_chunks):
        f0 = cid * step
        f1 = min(total_frames, (cid + 1) * step)
        if f0 >= f1:
            continue
        out_c = str(chunks_dir / f"chunk_{cid:02d}.mp4")
        jobs.append((cid, f0, f1, str(timeline_path), str(eq_dir), str(repo_root), fps, out_c))

    print(f"Rendering {total_frames} frames ({total_sec:.1f}s @ {fps}fps, {W}x{H}) across {len(jobs)} CPU workers...")
    with Pool(processes=len(jobs)) as pool:
        chunk_files = pool.map(_render_chunk_mp4, jobs)

    # Concat chunks losslessly + mux master_audio.wav -> final MP4!
    concat_txt = chunks_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{Path(cf).resolve()}'" for cf in chunk_files) + "\n")
    master_wav = timeline_path.parent / "master_audio.wav"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.check_call([
        ffmpeg_exe, "-y", "-loglevel", "warning",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-i", str(master_wav),
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        "-shortest",
        str(out_mp4),
    ])
    elapsed = time.time() - t0
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: Rendered {out_mp4} ({size_mb:.1f} MB, {total_sec/60:.2f} min) in {elapsed:.1f} s!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", action="store_true", help="Render 3x3 visual QA contact sheet only")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=18)
    args = ap.parse_args()

    vid_dir = Path(__file__).resolve().parent
    repo_root = vid_dir.parent
    build_dir = vid_dir / "build"
    timeline_path = build_dir / "timeline.json"
    eq_dir = build_dir / "eq_cache"

    print("Pre-rendering Computer Modern LaTeX equations...")
    pre_render_equations(eq_dir)

    if args.qa:
        render_qa_sheet(timeline_path, eq_dir, repo_root, build_dir / "qa_sheet.png")
    else:
        render_full_video(timeline_path, eq_dir, repo_root, vid_dir / "gyro_land_3b1b_summary.mp4", fps=args.fps, workers=args.workers)


if __name__ == "__main__":
    main()
