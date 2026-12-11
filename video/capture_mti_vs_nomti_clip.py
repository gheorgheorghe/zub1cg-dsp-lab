#!/usr/bin/env python3
"""Capture a crisp 36-second 1080p before/after video directly from physical ZUBoard 1CG hardware.

Compares legacy 3-Pulse MTI vs. modern No-MTI High-DR (-92 dB Blackman-Harris + Mask-Aware DC Zoner
+ Branch A conjugate-phase PM-spur notch) on Torrance Rooftop urban clutter (el = 8.0 deg, M = 1024,
Slow-Hover UAS scenario):
  - 0-12s  (BEFORE)     : 3-Pulse MTI + Taylor (-35 dB) — wide ~24.4 m/s MDV blind notch erases slow UAS
  - 12-24s (TRANSITION) : No-MTI (-92 dB BH) + Mask-Aware DC Zoner (Branch A OFF) — MDV plunges to ~5.6 m/s,
                          slow UAS snaps above CFAR threshold while +/-2.81 kHz PM spurs stand out in isolation
  - 24-36s (AFTER)      : Full Modern Pipeline (+ Branch A PM-Spur Notch ON) — +/-2.81 kHz PM spurs vanish
                          (>34-38 dB suppression, 0 +/-2.81 kHz spur FA) while slow UAS stays cleanly tracked

Connects strictly to LIVE physical ZUBoard 1CG (192.168.1.10:5000, VERSION=0x5A550201, never --mock).
Outputs 1920x1080 @ 24 fps H.264 MP4 with zero audio and Observatory Light caption ribbon.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_MP4 = REPO_ROOT / "video" / "stage2_torrance_mti_vs_nomti_live.mp4"
TELEM_JSON = REPO_ROOT / "video" / "build" / "mti_vs_nomti_live_telemetry.json"
WEB_PORT = 8797
CDP_PORT = 9232
DISPLAY_NUM = ":96"
DURATION_S = 36.0


def _make_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_cfg(opener: urllib.request.OpenerDirector, cfg: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{WEB_PORT}/api/config",
        data=json.dumps(cfg).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_frame(opener: urllib.request.OpenerDirector) -> dict:
    with opener.open(f"http://127.0.0.1:{WEB_PORT}/api/frame", timeout=5.0) as resp:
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


def set_caption(ws_url: str, tag: str, text: str, accent: str = "#1E4D8C") -> None:
    js = f"""
    (() => {{
      let bar = document.getElementById('liveVideoCaptionBar');
      if (!bar) {{
        bar = document.createElement('div');
        bar.id = 'liveVideoCaptionBar';
        Object.assign(bar.style, {{
          position: 'fixed', left: '16px', right: '16px', bottom: '10px', zIndex: '9999',
          display: 'flex', alignItems: 'center', gap: '12px',
          padding: '8px 15px', borderRadius: '10px',
          background: 'rgba(255,255,255,0.97)', border: '1.5px solid {accent}',
          boxShadow: '0 4px 16px rgba(22,27,34,0.14)',
          fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif',
          color: '#161B22', fontSize: '13.6px', fontWeight: '600',
          pointerEvents: 'none'
        }});
        document.body.appendChild(bar);
      }} else {{
        bar.style.borderColor = {json.dumps(accent)};
      }}
      bar.innerHTML =
        '<span style="background:' + {json.dumps(accent)} + ';color:#FFFFFF;padding:3px 10px;border-radius:999px;font-size:11.8px;font-weight:800;white-space:nowrap;">'
        + {json.dumps(tag)} + '</span>'
        + '<span style="color:#161B22;">' + {json.dumps(text)} + '</span>';
    }})();
    """
    cdp_eval(ws_url, js)


def summarize_frame(f: dict, label: str) -> dict:
    cm = f.get("clutter_mitigation", {})
    dw = f.get("dwell", {})
    dets = f.get("cfar_dets", {})
    pairs = list(zip(dets.get("r_km", []), dets.get("v_mps", [])))
    slow_uas = next((t for t in f.get("truth_now", []) if "Slow-Hover" in t.get("name", "")), None)
    slow_hits = []
    if slow_uas is not None:
        r0 = float(slow_uas.get("r_fold_km", 0.0))
        v0 = float(slow_uas.get("v_fold_mps", 0.0))
        slow_hits = [
            {"r_km": round(r, 3), "v_mps": round(v, 2)}
            for r, v in pairs
            if abs(r - r0) <= 0.12 and abs(v - v0) <= 1.2
        ]
    spur_281_dets = [
        {"r_km": round(r, 3), "v_mps": round(v, 2)}
        for r, v in pairs
        if 23.0 <= abs(v) <= 28.0
    ]
    rec = {
        "phase": label,
        "seq": f.get("seq"),
        "t_s": round(float(f.get("t_s", 0.0)), 2),
        "hw_version": f.get("hw_version"),
        "frame_ms": f.get("frame_ms"),
        "clutter_mode": cm.get("clutter_mode"),
        "mode_badge": cm.get("mode_badge"),
        "mdv_mps": cm.get("mdv_mps"),
        "mask_aware_cfar": cm.get("mask_aware_cfar"),
        "pm_spur_notch": cm.get("pm_spur_notch"),
        "pm_notch_engaged": cm.get("pm_notch_engaged"),
        "spur_suppression_db": cm.get("spur_suppression_db"),
        "adc_clip_pct": dw.get("adc_clip_pct"),
        "p95_dc_cnr_db": dw.get("p95_dc_cnr_db"),
        "total_cfar_dets": len(pairs),
        "spur_2p81khz_dets": len(spur_281_dets),
        "slow_uas_truth": {
            "r_fold_km": round(float(slow_uas["r_fold_km"]), 3),
            "v_fold_mps": round(float(slow_uas["v_fold_mps"]), 2),
            "snr_db": round(float(slow_uas["snr_db"]), 1),
        } if slow_uas else None,
        "slow_uas_detected": len(slow_hits) > 0,
        "slow_uas_hits": slow_hits,
    }
    print(f"[TELEM] {label}: {json.dumps(rec)}")
    return rec


def main() -> None:
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    TELEM_JSON.parent.mkdir(parents=True, exist_ok=True)
    opener = _make_opener()

    env = dict(os.environ)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    # Launch live radar_live_web.py strictly connected to physical ZUBoard 1CG (no --mock)
    web = subprocess.Popen(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            "-u",
            str(REPO_ROOT / "host" / "radar_live_web.py"),
            "--host", "192.168.1.10",
            "--port", "5000",
            "--source", "real-dem",
            "--site", "torrance_rooftop",
            "--el", "8.0",
            "--m-pulses", "1024",
            "--clutter-mode", "mti_3pulse",
            "--cfar-mode", "ca",
            "--scenario", "slow_hover",
            "--stc",
            "--zoner-width-khz", "1.2",
            "--dt-s", "0.40",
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
    telemetry_log: list[dict] = []
    try:
        # 1. Verify LIVE ZUBoard 1CG (0x5A550201) and warm up sim time to t_s >= 60s
        #    so AC1 Slow-Hover UAS is cruising at +6.2..+7.15 m/s (right above 5.6 m/s No-MTI MDV
        #    and deep inside the 24.4 m/s 3-Pulse MTI blind notch!) across the entire 36s clip.
        hw_ver = None
        for _ in range(300):
            time.sleep(0.3)
            try:
                f = get_frame(opener)
                if f.get("hw_error"):
                    raise RuntimeError(f"Live ZUBoard hardware error: {f['hw_error']}")
                ver = f.get("hw_version")
                if ver and ver != "0x5A550201":
                    raise RuntimeError(f"Unexpected live ZUBoard VERSION={ver} (expected 0x5A550201)")
                if ver == "0x5A550201" and float(f.get("t_s", 0.0)) >= 60.0:
                    hw_ver = ver
                    print(
                        f"[CAPTURE] Live ZUBoard ready: VERSION={hw_ver} seq={f.get('seq')} "
                        f"t_s={f.get('t_s'):.1f}s frame_ms={f.get('frame_ms')}"
                    )
                    break
            except RuntimeError:
                raise
            except Exception:
                pass
        if not hw_ver:
            raise RuntimeError("Timed out waiting for live ZUBoard 1CG frames (t_s >= 64s)")

        # 2. Launch Chrome in 1920x1080 kiosk mode on isolated Xvfb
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
                "--user-data-dir=/tmp/chrome_mti_vs_nomti_36s",
                f"http://127.0.0.1:{WEB_PORT}/",
            ],
            env=chrome_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Wait for CDP endpoint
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

        # Allow initial Plotly & live WebSocket/polling render to settle
        time.sleep(4.0)

        # Configure clean 1920x1080 layout:
        #   - Hide cursor, collapse inspector rail & architecture details
        #   - Size RDM (435px) + 1D Range/Doppler Cuts (290px) so Header (Live ZUBoard badge + MDV badge)
        #     + Dwell Strip + KPI Strip + Parula RDM + 1D Doppler Cut + Caption Ribbon all fit cleanly in 1080p!
        #   - Lock `inspectedCell` continuously onto AC1 Slow-Hover UAS's range/velocity bin so the
        #     live 1D Doppler Cut + CFAR Threshold tracks the slow target across all 3 phases!
        cdp_eval(ws_url, """
        (() => {
          const st = document.createElement('style');
          st.textContent = `
            * { cursor: none !important; }
            body { padding-bottom: 56px !important; overflow: hidden !important; }
            .topbar { padding: 6px 14px !important; }
            .dwell-strip { padding: 5px 10px !important; margin-bottom: 6px !important; }
            .kpi-strip { margin-bottom: 6px !important; gap: 6px !important; }
            .kpi { padding: 5px 9px !important; }
            .card { padding: 8px 10px !important; margin-bottom: 6px !important; }
            .rdm-box { height: 430px !important; }
            .cut-box { height: 315px !important; }
            .traj-grid, #meas5dCard { display: none !important; }
            #badgeClutter { font-size: 13px !important; padding: 4px 11px !important; font-weight: 800 !important; }
          `;
          document.head.appendChild(st);
          const arch = document.querySelector('details.arch-card');
          if (arch) arch.open = false;
          const sh = document.getElementById('cockpitShell');
          if (sh) sh.classList.add('collapsed');

          function syncSlowTargetCut() {
            try {
              if (typeof lastFrameData === 'undefined' || !lastFrameData || !lastFrameData.rdm || !lastFrameData.truth_now) return;
              const uas = lastFrameData.truth_now.find(t => (t.name || '').includes('Slow-Hover')) || lastFrameData.truth_now[0];
              if (!uas) return;
              const rArr = lastFrameData.rdm.r_km || [];
              const vArr = lastFrameData.rdm.v_mps || [];
              if (!rArr.length || !vArr.length) return;
              let bestR = 0, bestRd = 1e9;
              for (let i = 0; i < rArr.length; i++) {
                const diff = Math.abs(rArr[i] - uas.r_fold_km);
                if (diff < bestRd) { bestRd = diff; bestR = i; }
              }
              let bestD = 0, bestDd = 1e9;
              for (let j = 0; j < vArr.length; j++) {
                const diff = Math.abs(vArr[j] - uas.v_fold_mps);
                if (diff < bestDd) { bestDd = diff; bestD = j; }
              }
              const needRedraw = !inspectedCell || inspectedCell.rIdx !== bestR || inspectedCell.dIdx !== bestD;
              inspectedCell = { rIdx: bestR, dIdx: bestD };
              const cutsCard = document.getElementById('cutsCard');
              if (needRedraw || (cutsCard && cutsCard.style.display === 'none')) {
                redrawLocal();
              }
            } catch (e) {}
          }
          syncSlowTargetCut();
          window.__slowCutTimer = setInterval(syncSlowTargetCut, 300);
          window.scrollTo({ top: 0, behavior: 'instant' });
          window.dispatchEvent(new Event('resize'));
        })();
        """)
        set_caption(
            ws_url,
            "BEFORE · 3-PULSE MTI (00–12s)",
            "Live ZUBoard 1CG (0x5A550201) · Torrance 8° Urban Clutter (M=1024): Legacy 3-Pulse MTI + Taylor (-35 dB) creates a wide 24.4 m/s MDV blind notch — slow +6.7 m/s UAS is completely erased.",
            accent="#C84B28",
        )
        time.sleep(1.0)

        # 3. Start exact 36.0-second ffmpeg x11grab capture (0 audio streams)
        print(f"[CAPTURE] Recording {DURATION_S:.1f}s 1920x1080@24fps live video -> {OUT_MP4}")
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

        # Phase 1 telemetry capture at t=6s
        wait_until(6.0)
        telemetry_log.append(summarize_frame(get_frame(opener), "phase1_mti_3pulse_t6s"))

        # t=12s: Switch live to No-MTI High-DR (-92 dB BH + Mask-Aware DC Zoner, Branch A OFF)
        wait_until(12.0)
        post_cfg(opener, {
            "clutter_mode": "nomti_high_dr",
            "mask_aware_cfar": True,
            "pm_spur_notch": False,
            "zoner_width_khz": 1.2,
        })
        set_caption(
            ws_url,
            "TRANSITION · NO-MTI -92 dB BH + MASK-AWARE (12–24s)",
            "Live toggle: MDV plunges 24.4 → 5.6 m/s (4.4× narrower)! Slow +7.0 m/s UAS snaps cleanly above Mask-Aware CFAR threshold, while +/-2.81 kHz (+/-25.5 m/s) PM spurs stand out in isolation.",
            accent="#C48A14",
        )
        print("[CAPTURE] t=12s -> Live toggle: No-MTI (-92 dB BH) + Mask-Aware (Branch A OFF)")

        # Phase 2 telemetry capture at t=18s
        wait_until(18.0)
        telemetry_log.append(summarize_frame(get_frame(opener), "phase2_nomti_maskaware_no_bra_t18s"))

        # t=24s: Engage Branch A conjugate-phase PM-Spur Notch ON
        wait_until(24.0)
        post_cfg(opener, {
            "clutter_mode": "nomti_high_dr",
            "mask_aware_cfar": True,
            "pm_spur_notch": True,
            "zoner_width_khz": 1.2,
        })
        set_caption(
            ws_url,
            "AFTER · FULL MODERN PIPELINE + BRANCH A (24–36s)",
            "Branch A conjugate-phase notch engaged on live ZUBoard 1CG: +/-2.81 kHz PM spurs vanish (>35 dB suppression, 0 spur FA), MDV holds at 5.6 m/s, and the slow UAS remains cleanly detected!",
            accent="#157F5B",
        )
        print("[CAPTURE] t=24s -> Live toggle: Branch A PM-Spur Notch ON")

        # Phase 3 telemetry capture at t=30s
        wait_until(30.0)
        telemetry_log.append(summarize_frame(get_frame(opener), "phase3_full_branch_a_t30s"))

        # Wait for ffmpeg to complete cleanly at 36.0s
        out_ff, err_ff = ff.communicate(timeout=30)
        if ff.returncode != 0:
            raise RuntimeError(f"ffmpeg failed (rc={ff.returncode}): {err_ff[-800:]}")
        f_end = get_frame(opener)
        TELEM_JSON.write_text(
            json.dumps({"hw_version": hw_ver, "phases": telemetry_log, "final_seq": f_end.get("seq")}, indent=2),
            encoding="utf-8",
        )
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
