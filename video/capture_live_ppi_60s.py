#!/usr/bin/env python3
"""Capture a 60-second 1080p live PPI & RDM video directly from physical ZUBoard 1CG hardware.

Drives `host/radar_live_web.py` connected to the live ZUBoard 1CG (`192.168.1.10:5000`,
`PROJECT=stage2_radar_ai`, `VERSION=0x5A550201`), renders the Observatory Light Plotly.js
RadarHOOTL cockpit in Google Chrome inside an isolated 1920x1080 Xvfb display,
choreographs live hardware register changes (PL 3-pulse MTI CTRL[8], CA/GO/OS-MED CFAR,
3-of-5 Multi-PRF cycling, High-G maneuver, and Torrance urban clutter) via `/api/config`
and Chrome DevTools Protocol, and records 60.0 seconds to MP4 (H.264, 24 fps, no audio).
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_MP4 = REPO_ROOT / "video" / "stage2_radar_live_ppi_60s.mp4"
WEB_PORT = 8796
CDP_PORT = 9231
DISPLAY_NUM = ":97"
DURATION_S = 60.0


def _make_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_cfg(opener: urllib.request.OpenerDirector, cfg: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{WEB_PORT}/api/config",
        data=json.dumps(cfg).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=4.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_frame(opener: urllib.request.OpenerDirector) -> dict:
    with opener.open(f"http://127.0.0.1:{WEB_PORT}/api/frame", timeout=4.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cdp_eval(ws_url: str, expr: str) -> None:
    rest = ws_url.split("://", 1)[1]
    hostport, path = rest.split("/", 1)
    host, port = hostport.split(":")
    path = "/" + path
    s = socket.create_connection((host, int(port)), timeout=5.0)
    try:
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {hostport}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        s.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
        payload = json.dumps(
            {"id": 1, "method": "Runtime.evaluate", "params": {"expression": expr}}
        ).encode("utf-8")
        mask = os.urandom(4)
        hdr = bytearray([0x81])
        n = len(payload)
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        s.sendall(bytes(hdr) + masked)
        s.settimeout(1.5)
        try:
            _ = s.recv(4096)
        except Exception:
            pass
    finally:
        s.close()


def set_caption(ws_url: str, tag: str, text: str) -> None:
    js = f"""
    (() => {{
      let bar = document.getElementById('liveVideoCaptionBar');
      if (!bar) {{
        bar = document.createElement('div');
        bar.id = 'liveVideoCaptionBar';
        Object.assign(bar.style, {{
          position: 'fixed', left: '16px', right: '16px', bottom: '12px', zIndex: '9999',
          display: 'flex', alignItems: 'center', gap: '12px',
          padding: '9px 16px', borderRadius: '10px',
          background: 'rgba(255,255,255,0.96)', border: '1.5px solid #1E4D8C',
          boxShadow: '0 4px 16px rgba(22,27,34,0.14)',
          fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif',
          color: '#161B22', fontSize: '14px', fontWeight: '600',
          pointerEvents: 'none'
        }});
        document.body.appendChild(bar);
      }}
      bar.innerHTML =
        '<span style="background:#1E4D8C;color:#FFFFFF;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:800;white-space:nowrap;">'
        + {json.dumps(tag)} + '</span>'
        + '<span style="color:#161B22;">' + {json.dumps(text)} + '</span>';
    }})();
    """
    cdp_eval(ws_url, js)


def main() -> None:
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    opener = _make_opener()

    env = dict(os.environ)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    web = subprocess.Popen(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            "-u",
            str(REPO_ROOT / "host" / "radar_live_web.py"),
            "--host", "192.168.1.10",
            "--port", "5000",
            "--source", "real-dem",
            "--site", "point_mugu_hilltop",
            "--el", "2.0",
            "--m-pulses", "2048",
            "--pl-mti", "off",
            "--cfar-mode", "ca",
            "--scenario", "nominal",
            "--map-style", "carto-positron",
            "--interval-ms", "140",
            "--web-port", str(WEB_PORT),
            "--no-browser",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    xvfb = subprocess.Popen(
        ["Xvfb", DISPLAY_NUM, "-screen", "0", "1920x1080x24", "-ac", "-nocursor"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    chrome = None
    ff = None
    try:
        # 1. Wait until live ZUBoard 1CG has streamed at least 4 CPIs
        hw_ver = None
        for _ in range(40):
            time.sleep(0.35)
            try:
                f = get_frame(opener)
                if f.get("hw_error"):
                    raise RuntimeError(f"Live hardware error: {f['hw_error']}")
                if f.get("seq", 0) >= 4:
                    hw_ver = f.get("hw_version")
                    print(f"[CAPTURE] Live ZUBoard streaming ready: VERSION={hw_ver} seq={f.get('seq')} frame_ms={f.get('frame_ms')}")
                    break
            except RuntimeError:
                raise
            except Exception:
                pass
        if not hw_ver:
            raise RuntimeError("Timed out waiting for live ZUBoard 1CG frames from radar_live_web.py")

        # 2. Launch Chrome in 1920x1080 kiosk mode on Xvfb
        chrome_env = dict(env)
        chrome_env["DISPLAY"] = DISPLAY_NUM
        chrome = subprocess.Popen(
            [
                "google-chrome",
                "--no-sandbox",
                "--disable-gpu-sandbox",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                f"--remote-debugging-port={CDP_PORT}",
                "--window-position=0,0",
                "--window-size=1920,1080",
                "--kiosk",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-infobars",
                "--proxy-bypass-list=127.0.0.1;localhost",
                "--user-data-dir=/tmp/chrome_radar_live_60s",
                f"http://127.0.0.1:{WEB_PORT}/",
            ],
            env=chrome_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Wait for CDP endpoint & initial Plotly render
        ws_url = None
        for _ in range(30):
            time.sleep(0.4)
            try:
                with opener.open(f"http://127.0.0.1:{CDP_PORT}/json", timeout=2.0) as r:
                    pages = json.loads(r.read().decode("utf-8"))
                for p in pages:
                    if p.get("type") == "page" and p.get("webSocketDebuggerUrl"):
                        ws_url = p["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                pass
        if not ws_url:
            raise RuntimeError("Failed to connect to Chrome DevTools Protocol")

        # Give Plotly & Carto basemap tiles time to finish initial render before frame 0
        time.sleep(5.5)

        # Hide cursor & set initial crisp Observatory Light caption
        cdp_eval(ws_url, """
          const st = document.createElement('style');
          st.textContent = '* { cursor: none !important; } body { padding-bottom: 56px; }';
          document.head.appendChild(st);
        """)
        set_caption(
            ws_url,
            "LIVE SILICON · 00–10s",
            "Avnet ZUBoard 1CG (0x5A550201) — Point Mugu Hilltop (el=2.0°, M=2048): Baseline CA-CFAR with PL 3P-MTI OFF showing zero-Doppler terrain/sea clutter ridge.",
        )
        time.sleep(0.6)

        # 3. Start exact 60.0-second ffmpeg x11grab capture
        print(f"[CAPTURE] Recording 60.0s 1920x1080@24fps live PPI & RDM video -> {OUT_MP4}")
        ff = subprocess.Popen(
            [
                "ffmpeg", "-y",
                "-f", "x11grab",
                "-draw_mouse", "0",
                "-framerate", "24",
                "-video_size", "1920x1080",
                "-i", DISPLAY_NUM,
                "-t", f"{DURATION_S:.1f}",
                "-an",
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(OUT_MP4),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        t0 = time.monotonic()

        def wait_until(sec: float) -> None:
            rem = sec - (time.monotonic() - t0)
            if rem > 0:
                time.sleep(rem)

        # t=10s: Collapse sidebar & architecture card so KPI + RDM + 2D PPI Map + Az/El fit together
        wait_until(10.0)
        cdp_eval(ws_url, """
          const d = document.querySelector('details.arch-card'); if (d) d.open = false;
          const sh = document.getElementById('cockpitShell'); if (sh) sh.classList.add('collapsed');
          document.querySelectorAll('.rdm-box').forEach(el => el.style.height = '415px');
          document.querySelectorAll('.traj-box').forEach(el => el.style.height = '390px');
          window.scrollTo({top: 0, behavior: 'instant'});
          window.dispatchEvent(new Event('resize'));
        """)
        set_caption(
            ws_url,
            "LIVE FPGA MTI · 10–22s",
            "Engaging FPGA CTRL[8] 3-Pulse Binomial MTI + GO-CFAR on live ZUBoard 1CG PL — zero-Doppler clutter plunges >75 dB while R5F tracks hold custody.",
        )

        # t=12s: Toggle PL 3P-MTI ON + GO-CFAR live on ZUBoard hardware!
        wait_until(12.0)
        post_cfg(opener, {"pl_mti": True, "cfar_mode": 1})
        print("[CAPTURE] t=12s -> Live FPGA PL-MTI ON + GO-CFAR")

        # t=22s: Enable 3-of-5 Staggered Multi-PRF M-of-N disambiguation & frame Blind-Zone + RDM + PPI
        wait_until(22.0)
        post_cfg(opener, {"prf_cycle_mode": "mprf_3of5"})
        print("[CAPTURE] t=22s -> Live 3-of-5 Staggered MPRF M-of-N enabled")
        set_caption(
            ws_url,
            "MULTI-PRF M-of-N · 22–34s",
            "Live 3-of-5 staggered PRF cycling (13.7–24.1 kHz) on ZUBoard 1CG — resolving 0–200 km range & Doppler ambiguities across consecutive dwells.",
        )
        time.sleep(1.5)
        cdp_eval(ws_url, "window.scrollTo({top: 120, behavior: 'smooth'});")

        # t=34s: Scroll smoothly to 2D PPI Map (0-200 km) + Az/El Skyplot + 5D Measurables + High-G maneuver
        wait_until(34.0)
        post_cfg(opener, {"prf_cycle_mode": "off", "scenario": "high_g", "m_pulses": 512, "pl_mti": True, "cfar_mode": 1})
        print("[CAPTURE] t=34s -> Live High-G 6G Weave scenario (M=512 high-FPS)")
        set_caption(
            ws_url,
            "LIVE 2D PPI & R5F TRACKS · 34–48s",
            "High-G 6G weaving fighter & CV escort — 2D Ground-Plane PPI (0–200 km), Az/El monopulse skyplot, and live 500 MHz Cortex-R5F Split-KNet + IMM-CV/CA.",
        )
        time.sleep(1.0)
        cdp_eval(ws_url, """
          const el = document.getElementById('plotTraj2D');
          if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});
        """)

        # t=48s: Switch live site to Torrance Rooftop urban clutter + OS-MED CFAR & return to full RDM+PPI split
        wait_until(48.0)
        post_cfg(opener, {"site": "torrance_rooftop", "el_deg": 2.0, "cfar_mode": 3, "pl_mti": True, "scenario": "crossing", "m_pulses": 512})
        print("[CAPTURE] t=48s -> Live Torrance Rooftop urban clutter + OS-MED CFAR + Crossing targets")
        set_caption(
            ws_url,
            "URBAN OS-MED CFAR · 48–60s",
            "Torrance Rooftop urban clutter (LA Basin) with FPGA OS-MED CFAR + 3P-MTI ON — live crossing aircraft on ZUBoard 1CG PL + Cortex-R5F.",
        )
        time.sleep(1.0)
        cdp_eval(ws_url, "window.scrollTo({top: 60, behavior: 'smooth'});")

        # Wait for ffmpeg to finish cleanly at exact 60.0s
        out_ff, err_ff = ff.communicate(timeout=30)
        if ff.returncode != 0:
            raise RuntimeError(f"ffmpeg failed (rc={ff.returncode}): {err_ff[-800:]}")
        f_end = get_frame(opener)
        print(
            f"[CAPTURE] DONE! Saved {OUT_MP4} ({OUT_MP4.stat().st_size:,} bytes) | "
            f"Final live seq={f_end.get('seq')} frame_ms={f_end.get('frame_ms')}"
        )
    finally:
        if ff is not None and ff.poll() is None:
            ff.terminate()
            try:
                ff.wait(timeout=5)
            except Exception:
                ff.kill()
        if chrome is not None:
            chrome.terminate()
            try:
                chrome.wait(timeout=4)
            except Exception:
                chrome.kill()
        web.terminate()
        try:
            web.wait(timeout=4)
        except Exception:
            web.kill()
        xvfb.terminate()
        try:
            xvfb.wait(timeout=4)
        except Exception:
            xvfb.kill()


if __name__ == "__main__":
    main()
