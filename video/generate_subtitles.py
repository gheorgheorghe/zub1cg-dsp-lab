#!/usr/bin/env python3
"""Generate clean, readable WebVTT & SRT subtitles from video/build/timeline.json
and soft-mux a toggleable mov_text subtitle stream into gyro_land_3b1b_summary.mp4.
"""

from __future__ import annotations
import json
from pathlib import Path
import re
import subprocess
import imageio_ffmpeg

# Clean up TTS-friendly phonetic spacing back into crisp technical notation for written captions!
CLEAN_SUBS = [
    (r"\bP I D\b", "PID"),
    (r"\bP I\b", "PI"),
    (r"\bA G C\b", "AGC"),
    (r"\bP L L\b", "PLL"),
    (r"\bC L Q Adv\b", "CLQAdv"),
    (r"\bC L Q\b", "CLQ"),
    (r"\bF T R\b", "FTR"),
    (r"\bT O B\b", "TOB"),
    (r"\bB T one\b", "BT1"),
    (r"\bB T two\b", "BT2"),
    (r"\bB X one\b", "BX1"),
    (r"\bB X two\b", "BX2"),
    (r"\bB T Sweep\b", "BT-Sweep"),
    (r"\bB T sweep\b", "BT-Sweep"),
    (r"\bS O 3\b", "SO(3)"),
    (r"\bd B\b", "dB"),
    (r"\bdash-O-zero\b", "-O0"),
    (r"\bD X\b", "DX"),
    (r"\bD Y\b", "DY"),
    (r"\bS X ref\b", "SX_ref"),
    (r"\bS X\b", "SX"),
    (r"\bS Y\b", "SY"),
    (r"\bI Q\b", "I/Q"),
    (r"\bX Y\b", "X/Y"),
    (r"\bd Q\b", "dQ"),
    (r"\bA sub g\b", "A_g"),
    (r"\bV sub B T\b", "V_BT"),
    (r"\btheta sub omega\b", "θ_ω"),
    (r"\bdelta f net\b", "Δf_net"),
    (r"\bdelta omega\b", "Δω"),
    (r"\bzero x sixteen D one\b", "0x16D1"),
    (r"\bzero x zero six D one\b", "0x06D1"),
    (r"\bdelta-omega-times-S-X\b", "Δω·SX"),
]


def clean_caption_text(s: str) -> str:
    out = s
    for pat, rep in CLEAN_SUBS:
        out = re.sub(pat, rep, out)
    return out


def split_into_cues(text: str, max_chars: int = 76) -> list[str]:
    """Split a beat into natural sentence/clause subtitle cues (~1-2 lines each)."""
    # First split into sentences keeping punctuation
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()]
    cues: list[str] = []
    for sent in sents:
        if len(sent) <= max_chars:
            cues.append(sent)
            continue
        # Split long sentences on commas/em-dashes/semicolons where possible
        clauses = [c.strip() for c in re.split(r"(?<=[,;—])\s+|(?<=—)", sent) if c.strip()]
        buf = ""
        for cl in clauses:
            if not buf:
                buf = cl
            elif len(buf) + 1 + len(cl) <= max_chars:
                buf = f"{buf} {cl}"
            else:
                cues.append(buf)
                buf = cl
        if buf:
            cues.append(buf)

    # Final safety pass: wrap any cue still > max_chars into balanced chunks
    final_cues: list[str] = []
    for c in cues:
        if len(c) <= max_chars + 12:
            final_cues.append(c)
        else:
            words = c.split()
            mid = len(words) // 2
            final_cues.append(" ".join(words[:mid]))
            final_cues.append(" ".join(words[mid:]))
    return final_cues


def wrap_two_lines(text: str, max_line: int = 44) -> str:
    if len(text) <= max_line:
        return text
    words = text.split()
    best_i = len(words) // 2
    best_diff = 10**9
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        diff = abs(len(l1) - len(l2))
        if diff < best_diff:
            best_diff = diff
            best_i = i
    return " ".join(words[:best_i]) + "\n" + " ".join(words[best_i:])


def fmt_ts(sec: float, sep: str = ".") -> str:
    ms = int(round(max(0.0, sec) * 1000))
    hh = ms // 3_600_000
    mm = (ms % 3_600_000) // 60_000
    ss = (ms % 60_000) // 1000
    rem = ms % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{rem:03d}"


def main() -> None:
    vid_dir = Path(__file__).resolve().parent
    repo_root = vid_dir.parent
    tl = json.loads((vid_dir / "build" / "timeline.json").read_text())

    cues: list[tuple[float, float, str]] = []
    for b in tl["beats"]:
        t0 = float(b["speech_start"])
        dur = float(b["speech_dur"])
        # Split on raw spoken text first so timing proportions match actual spoken words!
        raw_parts = split_into_cues(b["text"], max_chars=78)
        # Weight each cue's duration by spoken length (+ small pause weight for punctuation)
        weights = [max(8, len(p) + 5 * p.count(",") + 9 * p.count(".") + 7 * p.count("—")) for p in raw_parts]
        w_sum = float(sum(weights))
        cur = t0
        for p, w in zip(raw_parts, weights):
            dt = dur * (w / w_sum)
            display = wrap_two_lines(clean_caption_text(p), max_line=46)
            cues.append((cur, cur + dt - 0.04, display))
            cur += dt

    # Write WebVTT -> studies/gyro_land_subtitles.vtt
    vtt_lines = ["WEBVTT", ""]
    srt_lines = []
    for i, (s, e, txt) in enumerate(cues, 1):
        vtt_lines.append(f"{fmt_ts(s, '.')} --> {fmt_ts(e, '.')}")
        vtt_lines.append(txt)
        vtt_lines.append("")

        srt_lines.append(str(i))
        srt_lines.append(f"{fmt_ts(s, ',')} --> {fmt_ts(e, ',')}")
        srt_lines.append(txt)
        srt_lines.append("")

    vtt_path = repo_root / "studies" / "gyro_land_subtitles.vtt"
    srt_path = vid_dir / "gyro_land_3b1b_summary.srt"
    vtt_path.write_text("\n".join(vtt_lines), encoding="utf-8")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
    print(f"Generated {len(cues)} subtitle cues -> {vtt_path.name} & {srt_path.name}")

    # Soft-mux toggleable English mov_text subtitles into MP4 (zero video/audio re-encode!)
    mp4 = vid_dir / "gyro_land_3b1b_summary.mp4"
    tmp_mp4 = vid_dir / "build" / "gyro_land_with_subs.mp4"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.check_call([
        ffmpeg_exe, "-y", "-loglevel", "warning",
        "-i", str(mp4),
        "-i", str(srt_path),
        "-map", "0:v", "-map", "0:a", "-map", "1:0",
        "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
        "-metadata:s:s:0", "language=eng",
        "-metadata:s:s:0", "title=English",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ])
    tmp_mp4.replace(mp4)
    print(f"Soft-muxed mov_text English subtitle track into {mp4} ({mp4.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
