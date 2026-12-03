#!/usr/bin/env python3
"""18-Core Parallel 1080p 30fps 3Blue1Brown-Style Renderer for Shipped Stage 1 (Gyro-Land).

Usage:
  # 1. Render 100%-beat QA contact sheets (all 23 beats -> video/build/qa_sheet_1..3.png):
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
    scene_ch1_01_intro_wineglass,
    scene_ch1_02_coriolis,
    scene_ch2_01_lockin_pi,
    scene_ch2_02_four_loops,
    scene_ch3_01_zuboard_fp,
    scene_ch3_02_bugs,
    scene_ch4_01_quad_and_64,
    scene_ch4_02_ringdown_tumble,
    scene_ch5_01_selfcal_tob,
)
from scenes_ch6_to_ch8 import (
    scene_ch6_01_temp_and_bt,
    scene_ch6_02_sign_paradox,
    scene_ch6_03_singularity,
    scene_ch7_01_dynamics_schmitt,
    scene_ch8_01_v4_silicon,
)
from scenes_ch9_to_ch12 import (
    scene_ch9_01_gn_tuning,
    scene_ch9_02_r5f_lms,
    scene_ch10_01_gpu_tcn_eskf,
    scene_ch10_02_r5f_int8_gate1,
    scene_ch11_01_triad_200mhz,
    scene_ch11_02_adev_7decade,
    scene_ch12_01_ins_missions,
    scene_ch12_02_pleiades_mci,
    scene_ch12_03_shipped_finale,
)

SCENE_MAP = {
    "ch1_01_intro_wineglass":  scene_ch1_01_intro_wineglass,
    "ch1_02_coriolis":         scene_ch1_02_coriolis,
    "ch2_01_lockin_pi":        scene_ch2_01_lockin_pi,
    "ch2_02_four_loops":       scene_ch2_02_four_loops,
    "ch3_01_zuboard_fp":       scene_ch3_01_zuboard_fp,
    "ch3_02_bugs":             scene_ch3_02_bugs,
    "ch4_01_quad_and_64":      scene_ch4_01_quad_and_64,
    "ch4_02_ringdown_tumble":  scene_ch4_02_ringdown_tumble,
    "ch5_01_selfcal_tob":      scene_ch5_01_selfcal_tob,
    "ch6_01_temp_and_bt":      scene_ch6_01_temp_and_bt,
    "ch6_02_sign_paradox":     scene_ch6_02_sign_paradox,
    "ch6_03_singularity":      scene_ch6_03_singularity,
    "ch7_01_dynamics_schmitt": scene_ch7_01_dynamics_schmitt,
    "ch8_01_v4_silicon":       scene_ch8_01_v4_silicon,
    "ch9_01_gn_tuning":        scene_ch9_01_gn_tuning,
    "ch9_02_r5f_lms":          scene_ch9_02_r5f_lms,
    "ch10_01_gpu_tcn_eskf":    scene_ch10_01_gpu_tcn_eskf,
    "ch10_02_r5f_int8_gate1":  scene_ch10_02_r5f_int8_gate1,
    "ch11_01_triad_200mhz":    scene_ch11_01_triad_200mhz,
    "ch11_02_adev_7decade":    scene_ch11_02_adev_7decade,
    "ch12_01_ins_missions":    scene_ch12_01_ins_missions,
    "ch12_02_pleiades_mci":    scene_ch12_02_pleiades_mci,
    "ch12_03_shipped_finale":  scene_ch12_03_shipped_finale,
}

# Worker globals (initialized once per process)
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
    metrics_path = Path(timeline_path).parent / "metrics.json"
    _DATA = {
        "metrics": json.loads(metrics_path.read_text()),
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

    # Smooth 0.35 s dip at beat boundaries
    fade = 1.0
    if frame_idx < _FPS:
        fade = ramp(t, 0.0, 0.85)
    elif t > total_sec - 1.5:
        fade = 1.0 - ramp(t, total_sec - 1.5, total_sec - 0.15)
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


def render_qa_sheets(timeline_path: Path, eq_dir: Path, repo_root: Path, out_dir: Path) -> None:
    """Render 100%-beat QA contact sheets (3x3 tiles/page) at u = 0.75 + update watch poster."""
    _init_worker(str(timeline_path), str(eq_dir), str(repo_root), 30)
    beats = _TIMELINE["beats"]
    tiles: list[tuple[str, Image.Image]] = []

    for b in beats:
        # Sample beat 0 both at u=0.22 (intro title card) and u=0.75 (wineglass mode), others at u=0.75
        u_sample = 0.78 if b["id"] != "ch12_03_shipped_finale" else 0.58
        t_sample = b["start"] + u_sample * (b["end"] - b["start"])
        fi = int(round(t_sample * 30))
        bgra = np.frombuffer(_render_single_frame_bgra(fi), dtype=np.uint8).reshape((H, W, 4))
        rgb = bgra[:, :, [2, 1, 0]]
        # Assert non-blank frame!
        std_luma = float(np.std(rgb))
        if std_luma < 8.0:
            raise AssertionError(f"QA frame for beat {b['id']} appears blank (std={std_luma:.2f})")
        tiles.append((b["id"], Image.fromarray(rgb).resize((640, 360), Image.Resampling.LANCZOS)))

    # Also capture opening GYRO-LAND title card (u=0.22 of beat 0) as poster thumbnail!
    b0 = beats[0]
    fi_poster = int(round((b0["start"] + 0.22 * (b0["end"] - b0["start"])) * 30))
    bgra_p = np.frombuffer(_render_single_frame_bgra(fi_poster), dtype=np.uint8).reshape((H, W, 4))
    rgb_p = bgra_p[:, :, [2, 1, 0]]
    poster_path = repo_root / "studies" / "thumbs" / "gyro_land_video.png"
    poster_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_p).resize((960, 540), Image.Resampling.LANCZOS).save(str(poster_path))
    print(f"Updated poster thumbnail -> {poster_path}")

    # Also add closing finale card (u=0.90 of last beat) so 24 tiles = 3 full 8/9-tile pages
    blast = beats[-1]
    fi_end = int(round((blast["start"] + 0.90 * (blast["end"] - blast["start"])) * 30))
    bgra_e = np.frombuffer(_render_single_frame_bgra(fi_end), dtype=np.uint8).reshape((H, W, 4))
    tiles.append(("closing_card", Image.fromarray(bgra_e[:, :, [2, 1, 0]]).resize((640, 360), Image.Resampling.LANCZOS)))

    per_page = 9
    n_pages = int(math.ceil(len(tiles) / float(per_page)))
    for pg in range(n_pages):
        chunk = tiles[pg * per_page : (pg + 1) * per_page]
        sheet = Image.new("RGB", (640 * 3, 360 * 3), (9, 12, 19))
        for i, (_bid, im) in enumerate(chunk):
            sheet.paste(im, ((i % 3) * 640, (i // 3) * 360))
        out_png = out_dir / f"qa_sheet_{pg + 1}.png"
        sheet.save(str(out_png))
        print(f"QA Contact Sheet {pg + 1}/{n_pages} ({len(chunk)} beats) -> {out_png}")


def render_full_video(timeline_path: Path, eq_dir: Path, repo_root: Path, out_mp4: Path, fps: int = 30, workers: int = 18) -> None:
    t0 = time.time()
    meta = json.loads(timeline_path.read_text())
    total_sec = meta["total_sec"]
    total_frames = int(math.ceil(total_sec * fps))
    chunks_dir = timeline_path.parent / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Clear old chunk files before parallel render
    for old in chunks_dir.glob("chunk_*.mp4"):
        old.unlink()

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
    ap.add_argument("--qa", action="store_true", help="Render 100%-beat QA contact sheets + poster only")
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
        render_qa_sheets(timeline_path, eq_dir, repo_root, build_dir)
    else:
        render_full_video(timeline_path, eq_dir, repo_root, vid_dir / "gyro_land_3b1b_summary.mp4", fps=args.fps, workers=args.workers)


if __name__ == "__main__":
    main()
