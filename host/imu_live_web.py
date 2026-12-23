#!/usr/bin/env python3
"""ZUBoard 1CG IMU HOOTL — Live Interactive IMU, INS & Star-Tracker Web Cockpit.

Thin CLI and HTTP server entrypoint backed by the modular ``host.hootl`` package:
  - ``host.hootl.scenarios``     : 15 trajectory builders, geodetic anchors, OSM/DEM/TLE loaders
  - ``host.hootl.sensor_models`` : gyro tier presets, ADEV curves, mock triad, 15-state ESKF
  - ``host.hootl.state``         : threaded ZUBoard 1CG PL/DMA engine, GNC, and multi-gyro FDI

Usage:
  # Live on ZUBoard 1CG (after `PROJECT=stage1_mems make boot`):
  PYTHONPATH=. .venv/bin/python host/imu_live_web.py --host 192.168.1.10

  # Offline verification (--mock):
  PYTHONPATH=. .venv/bin/python host/imu_live_web.py --mock --no-browser
"""

from __future__ import annotations

import argparse
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit
import webbrowser

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from host.generate_hil_imu_csvs import CTRL_AXIS_BCAST, CTRL_SOFT_RST, TIERS  # noqa: E402
from model.mems_gyro_model import DEG2RAD, RAD2DEG  # noqa: E402, F401
from host.hootl.scenarios import (  # noqa: E402, F401
    G_MOON,
    PLEIADES_STARS,
    R_WGS84_M,
    SCENARIO_GEO_ANCHORS,
    SCENARIO_META,
    _build_hypersonic_hgv_cockpit_truth,
    _fit_map_zoom,
    _load_r5f_fc_summary,
    _xyz_to_latlon,
    build_booster_rtls_truth,
    build_lunar_lander_truth,
    build_monaco_gp_truth,
    build_pikes_peak_truth,
    build_real_adsb_737_truth,
    build_real_iss_leo_truth,
    build_sf_ggb_truth,
    build_stelvio_truth,
    build_submarine_canyon_truth,
    build_t38_maneuvers_truth,
    build_wingsuit_truth,
)
from host.hootl.sensor_models import (  # noqa: E402, F401
    BASELINE_MODES,
    FILTER_LABELS,
    FILTER_SHORT_LABELS,
    TIER_LABELS,
    TIER_SHORT_LABELS,
    StreamingMockTriad,
    StreamingNavFilter,
    _attitude_err_deg,
    _build_effective_tier_cfg,
    _load_saved_adev_presets,
    _preset_gyro_params,
    _rotvec_to_mat,
    _skew,
    _yaw_err_deg,
)
from host.hootl.state import (  # noqa: E402, F401
    CTRL_PL_TCN_EN,
    REG_TCN_BIAS_MDPH,
    REG_TCN_BIAS_RAW_MDPH,
    REG_TCN_STATUS,
    REG_TCN_TEMP_Q8,
    STAGE1_V4_VERSION,
    LiveIMUServerState,
    _s32_from_u32,
)

_WEB_DIR = Path(__file__).resolve().parent / "web"
_ASSET_MIME_TYPES: dict[str, str] = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
}
_STATIC_ASSET_CACHE: dict[str, tuple[bytes, bytes, str]] = {}


def _load_static_asset(rel_path: str) -> tuple[bytes, bytes, str] | None:
    """Safely load and cache a static frontend asset under host/web/."""
    cached = _STATIC_ASSET_CACHE.get(rel_path)
    if cached is not None:
        return cached
    clean_rel = rel_path.lstrip("/")
    target = (_WEB_DIR / clean_rel).resolve()
    if _WEB_DIR.resolve() not in target.parents or not target.is_file():
        return None
    mime = _ASSET_MIME_TYPES.get(target.suffix.lower())
    if mime is None:
        return None
    raw = target.read_bytes()
    gz = gzip.compress(raw, compresslevel=5) if len(raw) >= 1024 else raw
    entry = (raw, gz, mime)
    _STATIC_ASSET_CACHE[rel_path] = entry
    return entry


# ---------------------------------------------------------------------------
# Observatory Light Interactive Plotly.js Web Dashboard HTML
# ---------------------------------------------------------------------------
HTML_PAGE = (Path(__file__).resolve().parent / "web" / "imu_live.html").read_text(encoding="utf-8")
HTML_PAGE_BYTES = HTML_PAGE.encode("utf-8")
HTML_PAGE_GZIP = gzip.compress(HTML_PAGE_BYTES, compresslevel=5)
_TERRAIN_DEM_PATH = Path(__file__).resolve().parent / "web" / "imu_terrain_dem.json"
TERRAIN_DEM_BYTES = _TERRAIN_DEM_PATH.read_bytes() if _TERRAIN_DEM_PATH.exists() else b"{}"
TERRAIN_DEM_GZIP = gzip.compress(TERRAIN_DEM_BYTES, compresslevel=5)


def make_handler(state: LiveIMUServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _accepts_gzip(self) -> bool:
            return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

        def _send_bytes(
            self,
            raw: bytes,
            content_type: str,
            code: int = 200,
            precompressed_gz: bytes | None = None,
        ) -> None:
            use_gz = self._accepts_gzip() and len(raw) >= 1024
            body = (precompressed_gz if precompressed_gz is not None else gzip.compress(raw, compresslevel=4)) if use_gz else raw
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                if use_gz:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send_bytes(raw, "application/json", code=code)

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                self._send_bytes(HTML_PAGE_BYTES, "text/html; charset=utf-8", precompressed_gz=HTML_PAGE_GZIP)
            elif path == "/api/adev_presets":
                self._send_json(state.adev_presets)
            elif path == "/api/ftrt_status":
                inc = (qs.get("slim", ["0"])[0] != "1")
                self._send_json(state.get_ftrt_status(include_results=inc))
            elif path == "/api/terrain":
                self._send_bytes(TERRAIN_DEM_BYTES, "application/json", precompressed_gz=TERRAIN_DEM_GZIP)
            elif path.startswith("/assets/"):
                asset = _load_static_asset(path[len("/assets/"):])
                if asset is None:
                    self.send_error(404)
                else:
                    raw_a, gz_a, mime_a = asset
                    self._send_bytes(raw_a, mime_a, precompressed_gz=gz_a)
            elif path in ("/api/state", "/api/telemetry"):
                slim = (qs.get("slim", ["0"])[0] == "1")
                client_rgen = int(qs.get("rgen", ["-1"])[0]) if qs.get("rgen") else -1
                since_seq = int(qs.get("since_seq", ["-1"])[0]) if qs.get("since_seq") else -1
                hist_limit = int(qs.get("hist_limit", ["0"])[0]) if qs.get("hist_limit") else 0
                with state.lock:
                    if state.latest_payload:
                        payload = dict(state.latest_payload)
                        live_cfg = state._snapshot_cfg_locked()
                        # Keep payload.reset_gen & scenario atomic with the committed chunk so
                        # callers waiting on reset_gen > prev never observe a torn old-scenario payload
                        # (including while _run_loop is preloading an uncached scenario outside self.lock).
                        if (payload.get("reset_gen", 0) != state.reset_gen or state._reset_mission_flag) and "cfg" in payload:
                            live_cfg["scenario"] = payload["cfg"].get("scenario", live_cfg["scenario"])
                        payload["cfg"] = live_cfg
                        payload["faults"] = {
                            "thermal_rem_s": round(state.thermal_shock_rem_s, 1),
                            "thermal_cycle_active": bool(state.thermal_cycle_active),
                            "thermal_cycle_pct": int(
                                round(
                                    min(
                                        100.0,
                                        max(
                                            0.0,
                                            100.0 * (time.perf_counter() - state.thermal_cycle_t0) / max(state.thermal_cycle_dur_s, 0.2),
                                        ),
                                    )
                                )
                            )
                            if state.thermal_cycle_active
                            else 0,
                            "vib_rem_s": round(state.vib_burst_rem_s, 1),
                            "jam_rem_s": round(state.gnss_jam_rem_s, 1),
                        }
                        payload["guided_demo"] = state._snapshot_guided_demo_locked()
                    else:
                        payload = {
                            "seq": 0,
                            "reset_gen": 0,
                            "cfg": state._snapshot_cfg_locked(),
                            "faults": {
                                "thermal_rem_s": 0.0,
                                "thermal_cycle_active": False,
                                "thermal_cycle_pct": 0,
                                "vib_rem_s": 0.0,
                                "jam_rem_s": 0.0,
                            },
                            "guided_demo": state._snapshot_guided_demo_locked(),
                        }

                # Fast slim-mode optimizations for interactive browser polling (100% opt-in; full payload unchanged by default)
                cur_seq = int(payload.get("seq", 0))
                cur_rgen = int(payload.get("reset_gen", 0))
                if (
                    slim
                    and cur_seq > 0
                    and since_seq == cur_seq
                    and client_rgen == cur_rgen
                    and bool(payload.get("cfg", {}).get("paused", False))
                    and not bool(payload.get("guided_demo", {}).get("active", False))
                ):
                    self._send_json({
                        "unchanged": True,
                        "seq": cur_seq,
                        "reset_gen": cur_rgen,
                        "cfg": payload["cfg"],
                        "faults": payload["faults"],
                    })
                    return

                if slim:
                    if client_rgen == cur_rgen and "plan" in payload:
                        payload.pop("plan", None)
                    if client_rgen == cur_rgen and isinstance(payload.get("mars_moi"), dict):
                        mm_slim = dict(payload["mars_moi"])
                        mm_slim.pop("aerobraking", None)
                        mm_slim.pop("bplane", None)
                        payload["mars_moi"] = mm_slim
                    if hist_limit > 20:
                        for hk in ("hist_track", "hist_err", "hist_pl", "hist_ft"):
                            arr = payload.get(hk)
                            if isinstance(arr, list) and len(arr) > hist_limit:
                                payload[hk] = arr[-hist_limit:]

                self._send_json(payload)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/api/config":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    updates = json.loads(body.decode("utf-8"))
                except Exception:
                    self._send_json({"error": "invalid json"}, code=400)
                    return
                cfg = state.update_config(updates)
                with state.lock:
                    rgen = state.reset_gen
                self._send_json({"ok": True, "cfg": cfg, "reset_gen": rgen})
            elif parsed.path == "/api/ftrt_action":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(body.decode("utf-8"))
                except Exception:
                    self._send_json({"ok": False, "error": "invalid json"}, code=400)
                    return
                res, code = state.start_ftrt_action(req if isinstance(req, dict) else {})
                self._send_json(res, code=code)
            else:
                self.send_error(404)

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="IMU HOOTL — ZUBoard 1CG hardware-in-the-loop testbench for live MEMS gyro, INS, and star-tracker simulations."
    )
    ap.add_argument("--host", default="192.168.1.10", help="ZUBoard 1CG IPv4 address")
    ap.add_argument("--port", type=int, default=5000, help="ZUBoard UDP port")
    ap.add_argument("--web-port", type=int, default=8990, help="Local HTTP port for Plotly.js UI")
    ap.add_argument("--mock", action="store_true", help="Run offline using silicon-calibrated 3-axis DRG model")
    ap.add_argument("--scenario", default="auto", choices=list(SCENARIO_META.keys()))
    ap.add_argument("--tier", default="stage1_v4_selfcal", choices=list(TIERS.keys()))
    ap.add_argument("--filter-mode", default="eskf_ai", choices=list(FILTER_LABELS.keys()))
    ap.add_argument("--turbo-div", type=int, default=32, help="PL TICK_DIV (32 = 6.25 MHz @ 200 MHz, 22 = 10.91 MHz @ 240 MHz)")
    ap.add_argument(
        "--fs-hil-hz",
        type=float,
        default=250_000.0,
        choices=[125_000.0, 200_000.0, 250_000.0, 500_000.0, 1_000_000.0],
        help="Simulated PL physics tick rate (Hz): 125000 = 87.3x, 200000 = 54.5x, 250000 = 43.6x, 1000000 = 10.9x RT",
    )
    ap.add_argument("--pl-clk-mhz", type=float, default=200.0, help="ZUBoard PL fabric clock (MHz): 200 (Tier 1) or 240 (Tier 2)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    state = LiveIMUServerState(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.web_port), make_handler(state))
    url = f"http://127.0.0.1:{args.web_port}/"
    mode_tag = "MOCK" if args.mock else f"LIVE ZUBoard 1CG ({args.host}:{args.port})"
    print(f"IMU HOOTL [{mode_tag}] -> {url} (VER=0x{state.hw_version:08X})")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Live IMU Cockpit...")
    finally:
        state.stop_event.set()
        state.worker.join(timeout=2.0)
        if not state.mock and state.client is not None:
            try:
                state.client.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
            except Exception:
                pass
        server.server_close()


if __name__ == "__main__":
    main()
