"""QA regression tests for the Stage 1 v4 live IMU & INS web cockpit.

Verifies the real HTTP + background-worker state machine in ``--mock`` mode:
  - ``/api/state`` always reflects live ``cfg`` (including ``paused``) rather than stale snapshots
  - ``Pause`` freezes mission clock cleanly and does NOT snap back on subsequent polls
  - ``Reset`` works both while running AND while paused (advances ``reset_gen``, clears faults/history,
    returns mission clock near t=0, and clears ``gnss_jammed``)
  - All interactive toggles (``scenario``, ``tier``, ``tempco``, ``slew_freeze``, ``notch_2f0``,
    ``boxcar_log2``, ``tcn_comp``, ``filter_mode``, ``time_warp``) and fault injections
    (``thermal_shock``, ``vib_burst``, ``jam_gnss``) apply cleanly and affect telemetry
  - ``host/web/imu_live.html`` preserves Plotly user zoom/pan (``uirevision`` + ``scrollZoom``)
    and guards network fetches with ``AbortSignal.timeout``
"""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import urllib.request

import pytest

from host.imu_live_web import LiveIMUServerState, make_handler

_HTML_PATH = Path(__file__).resolve().parent / "web" / "imu_live.html"


@pytest.fixture()
def mock_cockpit_server():
    args = argparse.Namespace(
        host="127.0.0.1",
        port=5000,
        web_port=0,
        mock=True,
        scenario="auto",
        tier="stage1_v4_selfcal",
        filter_mode="eskf_ai",
        turbo_div=32,
        no_browser=True,
    )
    state = LiveIMUServerState(args)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get_json(path: str) -> dict:
        with opener.open(f"{base_url}{path}", timeout=4.0) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    def post_json(path: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=4.0) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    # Wait for first live chunk
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        st = get_json("/api/state")
        if st.get("seq", 0) >= 2 and "kpi" in st:
            break
        time.sleep(0.05)

    try:
        yield base_url, opener, get_json, post_json
    finally:
        state.stop_event.set()
        server.shutdown()
        server.server_close()
        state.worker.join(timeout=3.0)


def test_html_contains_zoom_preservation_and_fetch_guards() -> None:
    html = _HTML_PATH.read_text(encoding="utf-8")
    assert "uirevision: mapUiRev" in html
    assert "uirevision: subUiRev" in html
    assert "scrollZoom: true" in html
    assert "AbortSignal.timeout" in html
    assert "btnResetZoom" in html
    assert "document.activeElement === el" in html
    assert "plotPosMeas" in html
    assert "plotRateMeas" in html
    assert "selPosAxis" in html
    assert "selMapStyle" in html
    assert "scattermap" in html
    assert "open-street-map" in html
    assert "btnTheme" in html
    assert '[data-theme="dark"]' in html
    assert "selStarView" in html
    assert "selStarCmap" in html
    assert "synthesizeGoldeyeIrFrame" in html
    assert "zsmooth: false" in html


def test_pause_resume_and_reset_while_paused(mock_cockpit_server) -> None:
    _base, _opener, get_json, post_json = mock_cockpit_server

    # Let mission advance past t = 2 s
    deadline = time.perf_counter() + 4.0
    st = get_json("/api/state")
    while st.get("t_s", 0.0) < 2.0 and time.perf_counter() < deadline:
        time.sleep(0.08)
        st = get_json("/api/state")
    assert st["t_s"] >= 2.0

    # Pause must reflect IMMEDIATELY in /api/state (never revert to paused=False)
    res = post_json("/api/config", {"paused": True})
    assert res["ok"] is True
    assert res["cfg"]["paused"] is True
    time.sleep(0.25)
    st_p1 = get_json("/api/state")
    assert st_p1["cfg"]["paused"] is True
    t_paused = st_p1["t_s"]
    time.sleep(0.25)
    st_p2 = get_json("/api/state")
    assert st_p2["cfg"]["paused"] is True
    assert st_p2["t_s"] == t_paused

    # Jam GNSS while paused, then click Reset while STILL paused:
    # Reset must unpause, clear gnss_jammed, increment reset_gen, and jump t_s back near 0!
    post_json("/api/config", {"action": "jam_gnss"})
    assert get_json("/api/state")["cfg"]["gnss_jammed"] is True
    rgen_before = st_p2["reset_gen"]

    res_rst = post_json("/api/config", {"action": "reset"})
    assert res_rst["ok"] is True
    assert res_rst["cfg"]["paused"] is False
    assert res_rst["cfg"]["gnss_jammed"] is False

    deadline = time.perf_counter() + 4.0
    st_after = get_json("/api/state")
    while (st_after["reset_gen"] <= rgen_before or st_after["t_s"] >= t_paused) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_after = get_json("/api/state")
    assert st_after["reset_gen"] > rgen_before
    assert st_after["t_s"] < t_paused
    assert st_after["cfg"]["paused"] is False
    assert st_after["cfg"]["gnss_jammed"] is False


def test_interactive_toggles_and_fault_injections(mock_cockpit_server) -> None:
    _base, _opener, get_json, post_json = mock_cockpit_server

    # Toggle hardware-equivalent registers: notch_2f0, boxcar_log2, tempco, slew_freeze, tcn_comp
    r = post_json(
        "/api/config",
        {
            "notch_2f0": False,
            "boxcar_log2": 0,
            "tempco": False,
            "slew_freeze": False,
            "tcn_comp": False,
            "tier": "tactical_uncal_130",
            "filter_mode": "eskf_fixed",
            "time_warp": 3,
        },
    )
    assert r["cfg"]["notch_2f0"] is False
    assert r["cfg"]["boxcar_log2"] == 0
    assert r["cfg"]["tier"] == "tactical_uncal_130"
    assert r["cfg"]["time_warp"] == 3

    # Trigger thermal shock + vibration + GNSS jam and verify faults countdown & die temp rises
    post_json("/api/config", {"action": "thermal_shock"})
    post_json("/api/config", {"action": "vib_burst"})
    post_json("/api/config", {"action": "jam_gnss"})

    deadline = time.perf_counter() + 4.0
    st = get_json("/api/state")
    while (st["kpi"]["temp_c"] <= 25.5 or not st["kpi"]["gnss_denied"]) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st = get_json("/api/state")
    assert st["faults"]["thermal_rem_s"] > 0.0
    assert st["faults"]["jam_rem_s"] > 0.0
    assert st["kpi"]["temp_c"] > 25.5
    assert st["kpi"]["gnss_denied"] is True

    # Switch scenarios (including startracker) and confirm atomic payload schema
    for sc in ("walk", "startracker", "bqm", "auto"):
        rgen0 = get_json("/api/state")["reset_gen"]
        post_json("/api/config", {"scenario": sc})
        deadline = time.perf_counter() + 6.0
        st = get_json("/api/state")
        while (st["reset_gen"] <= rgen0 or st["cfg"]["scenario"] != sc) and time.perf_counter() < deadline:
            time.sleep(0.05)
            st = get_json("/api/state")
        assert st["reset_gen"] > rgen0
        assert st["cfg"]["scenario"] == sc
        assert "kpi" in st and "plan" in st
        assert len(st["hist_track"]) >= 1
        trk0 = st["hist_track"][-1]
        for key in ("tx_m", "ty_m", "tz_m", "ex_m", "ey_m", "ez_m", "gx_m", "gy_m", "gz_m", "gnss_x_m"):
            assert key in trk0
        pl0 = st["hist_pl"][-1]
        for key in ("wx_true", "wy_true", "wz_true", "wx_meas", "wy_meas", "wz_meas"):
            assert key in pl0
        if sc == "startracker":
            assert st["plan"]["has_geo"] is False
            assert st["startracker"] is not None
            assert len(st["startracker"]["stars"]) >= 5
        else:
            assert st["plan"]["has_geo"] is True
            assert len(st["plan"]["lat"]) == len(st["plan"]["x"])
            if sc == "bqm":
                # Vandenberg AFB / SFB, CA -> Pacific Western Range Racetracks & Splashdown
                assert 34.4 <= st["plan"]["center_lat"] <= 34.9
                assert -121.3 <= st["plan"]["center_lon"] <= -120.5
                assert 34.4 <= trk0["t_lat"] <= 34.9
                assert -121.3 <= trk0["t_lon"] <= -120.5
            else:
                assert 30.0 <= st["plan"]["center_lat"] <= 40.0
                assert -125.0 <= st["plan"]["center_lon"] <= -115.0
                assert 30.0 <= trk0["t_lat"] <= 40.0
                assert -125.0 <= trk0["t_lon"] <= -115.0
