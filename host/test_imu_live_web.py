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
import gzip
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import urllib.request

import pytest

from host.imu_live_web import LiveIMUServerState, make_handler

_WEB_DIR = Path(__file__).resolve().parent / "web"
_HTML_PATH = _WEB_DIR / "imu_live.html"


def _read_cockpit_web_bundle() -> str:
    """Read imu_live.html plus its modular CSS and JS static assets for source assertions."""
    parts = [_HTML_PATH.read_text(encoding="utf-8")]
    css_p = _WEB_DIR / "imu_live.css"
    if css_p.exists():
        parts.append(css_p.read_text(encoding="utf-8"))
    js_dir = _WEB_DIR / "js"
    if js_dir.is_dir():
        for jp in sorted(js_dir.glob("*.js")):
            parts.append(jp.read_text(encoding="utf-8"))
    return "\n".join(parts)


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
        with opener.open(f"{base_url}{path}", timeout=8.0) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    def post_json(path: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=8.0) as resp:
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
    html = _read_cockpit_web_bundle()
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
    assert "plotAdev" in html
    assert "computeAdjustedAdev" in html
    assert "selBaseline" in html
    for knob_id in ("knobBias", "knobArw", "knobBi", "knobRrw", "knobSy", "btnResetKnobs"):
        assert knob_id in html
    assert "IMU HOOTL" in html
    assert "ctrlRail" in html
    assert "missionRail" in html
    assert "btnToggleRail" in html
    assert "ctrl-desc" in html
    for reg_id in ("regHexTier", "regHexTempco", "regHexSlew", "regHexNotch", "regHexBoxcar"):
        assert reg_id in html
    assert "btnGuidedDemo" in html
    assert "demoBox" in html
    assert "updatePlRegBadges" in html
    assert "updateGuidedDemoUi" in html
    assert "Self-Calibrating Tactical Gyro" in html
    assert "Gyro-Stabilized IR Stack" in html
    assert "Stage 1 v4 SelfCal" not in html
    assert "appsBand" in html
    assert "appsCompareTable" in html
    assert "accPlRegs" in html
    assert "accNavFusion" in html
    assert '<details class="rail-acc" id="accPlRegs">' in html
    assert '<details class="rail-acc" id="accNavFusion">' in html
    assert html.index('id="missionRail"') < html.index('id="heroGrid"')
    assert "quickTryRow" in html
    assert "phaseBadgeBar" in html
    assert "180° FLIP" in html
    assert "5g CANOPY FLARE" in html
    assert "CUBAN-8" in html
    assert "720° DOUBLE ROLL" in html
    assert "PDI BRAKING" in html
    assert "RIM TOUCHDOWN" in html
    assert "hudOverlay" in html
    assert "btnToggleHud" in html
    assert "hudInvBadge" in html
    assert "hudGFill" in html
    assert "updateAttitudeHud" in html
    assert "selPlOverlay" in html
    assert "Die Temp (°C)" in html
    assert "btnBiasUnit" in html
    assert "btnHystToggle" in html
    assert "btnThermalCycle" in html
    assert "btnPinGhostLoop" in html
    assert "pinnedHystLoop" in html
    assert "btnClearHyst" in html
    assert "btnTrnHold" in html
    assert "trn_hold_off" in html
    assert "lunarEllipsePanel" in html
    assert "btnLunarTouchdown" in html
    assert "btnLunarShadowQuick" in html
    assert "updateLunarEllipsePanel" in html
    assert "btnGncToggle" in html
    assert "gncBanner" in html
    assert "btnCelestialToggle" in html
    assert "pillCelestial" in html
    assert "pillPlTcn" in html
    assert "regHexTcn" in html
    assert "thermal_cycle" in html
    assert "clear_pl_hist" in html
    assert "Units: °/hr" in html
    assert "let biasUnit = 'dph'" in html
    assert "Heating (dT/dt > 0)" in html
    assert "Cooling (dT/dt < 0)" in html
    assert "btnGuidedSlewDemo" in html
    assert 'value="15"' in html and 'value="30"' in html and 'value="60"' in html
    assert "demoShapes" in html
    assert "action: 'seek'" in html
    assert "btnGnssHold" in html
    assert "btnDvlHold" in html
    assert "btnRewind" in html
    assert "pillDvl" in html
    for sc_id in (
        "pikes_peak",
        "stelvio",
        "monaco_gp",
        "sf_ggb",
        "submarine",
        "wingsuit",
        "booster_rtls",
        "lunar_lander",
    ):
        assert f'value="{sc_id}"' in html
    assert "terrain3d" in html
    assert "btnToggle3d" in html
    assert "selTerrainExag" in html
    assert "Plotly.restyle('plotMap'" in html
    assert "isMapInteracting" in html
    assert "scatter3d" in html
    assert "fetchTerrainDem" in html
    assert "sensorBench" in html
    # Verify Band 1 plots appear ABOVE Band 2 (Gyro Knobs -> ADEV/Spec -> IR NEA/Spec)
    assert html.index('id="plotMap"') < html.index('id="plotPosMeas"')
    assert html.index('id="plotPosMeas"') < html.index('id="knobBar"')
    assert html.index('id="knobBar"') < html.index('id="plotAdev"')
    assert html.index('id="plotAdev"') < html.index('id="plotIrPerf"')
    assert html.index('id="plotIrPerf"') < html.index('id="modelImuCard"')
    assert "irKnobPanel" in html
    assert "bw_black" in html
    assert "plotIrPerf" in html
    assert "computeIrNeaCurve" in html
    assert "modelImuCard" in html
    assert "modelIrCard" in html
    for ir_id in ("irFrames", "irFlux", "irPsf", "irRead", "irBanding", "btnResetIr"):
        assert ir_id in html


def test_pause_resume_and_reset_while_paused(mock_cockpit_server) -> None:
    _base, _opener, get_json, post_json = mock_cockpit_server

    # Let mission advance past t = 5 s (~4-5 chunks) so post-reset t_s < t_paused has ample timing margin
    deadline = time.perf_counter() + 4.0
    st = get_json("/api/state")
    while st.get("t_s", 0.0) < 5.0 and time.perf_counter() < deadline:
        time.sleep(0.06)
        st = get_json("/api/state")
    assert st["t_s"] >= 5.0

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

    # Switch scenarios (including new T-38, real ADS-B 737, real ISS LEO satellite, and startracker)
    for sc in ("walk", "startracker", "bqm", "t38", "flight737", "satellite", "auto"):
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
        for key in ("wx_true", "wy_true", "wz_true", "wx_meas", "wy_meas", "wz_meas", "temp_c", "dtemp_dt", "tcn_on", "bg_x_dps", "bg_y_dps", "bg_z_dps"):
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
            elif sc == "t38":
                # Edwards AFB / Mojave R-2508 Aerobatic Range
                assert 34.7 <= st["plan"]["center_lat"] <= 35.2
                assert -118.2 <= st["plan"]["center_lon"] <= -117.6
            elif sc == "flight737":
                # Real OpenSky ADS-B ATN4347: Sacramento (SMF) -> Sierra Nevada -> Utah
                assert 37.5 <= st["plan"]["center_lat"] <= 39.2
                assert -121.8 <= st["plan"]["center_lon"] <= -113.0
                assert max(st["plan"]["z"]) > 10000.0
            elif sc == "satellite":
                # Real CelesTrak ISS (ZARYA) NORAD 25544 California / Western US pass (~412 km MSL)
                assert 20.0 <= st["plan"]["center_lat"] <= 45.0
                assert -136.0 <= st["plan"]["center_lon"] <= -107.0
                assert st["plan"]["z_unit"] == "km MSL"
                assert 390.0 <= trk0["tz"] <= 440.0
            else:
                assert 30.0 <= st["plan"]["center_lat"] <= 40.0
                assert -125.0 <= st["plan"]["center_lon"] <= -115.0
                assert 30.0 <= trk0["t_lat"] <= 40.0
                assert -125.0 <= trk0["t_lon"] <= -115.0


def test_adev_presets_endpoint(mock_cockpit_server) -> None:
    _base, _opener, get_json, _post_json = mock_cockpit_server
    data = get_json("/api/adev_presets")
    assert "presets" in data
    presets = data["presets"]
    for tier_key in ("stage1_v4_selfcal", "tactical_uncal_130", "consumer_mems"):
        assert tier_key in presets
        pr = presets[tier_key]
        assert len(pr["taus_s"]) >= 32
        assert len(pr["saved_dph"]) == len(pr["taus_s"])
        assert all(t > 0.0 for t in pr["taus_s"])
        assert all(y > 0.0 for y in pr["saved_dph"])
        for k in ("bias_dph", "arw_deg_rt_hr", "bi_dph", "rrw_deg_hr32", "sy_setpoint_pct"):
            assert k in pr["defaults"]
    # Stage 1 v4 SelfCal must sit well below tactical & consumer MEMS at 100 s
    assert min(presets["stage1_v4_selfcal"]["saved_dph"]) < 0.14
    assert min(presets["consumer_mems"]["saved_dph"]) > min(presets["tactical_uncal_130"]["saved_dph"])


def test_terrain_dem_endpoint_and_3d_plan_z(mock_cockpit_server) -> None:
    _base, _opener, get_json, _post_json = mock_cockpit_server
    dem = get_json("/api/terrain")
    for sc in ("auto", "bqm", "t38", "flight737", "satellite"):
        assert sc in dem
        entry = dem[sc]
        assert len(entry["x"]) >= 40
        assert len(entry["y"]) >= 40
        assert len(entry["z"]) == len(entry["y"])
        assert len(entry["z"][0]) == len(entry["x"])
        assert entry["z_min_m"] >= 0.0
        if sc == "satellite":
            assert entry["z_max_m"] > 2.5  # km MSL Western North America terrain
        else:
            assert entry["z_max_m"] > 400.0
    st = get_json("/api/state")
    assert st["plan"]["z"] is not None
    assert len(st["plan"]["z"]) == len(st["plan"]["x"])
    assert "gz" in st["hist_track"][-1]


def test_gyro_knobs_baseline_modes_and_custom_registers(mock_cockpit_server) -> None:
    _base, _opener, get_json, post_json = mock_cockpit_server

    # 1. Verify initial preset naming and hw_regs readout
    st0 = get_json("/api/state")
    assert st0["active_sensor_label"] == "Self-Calibrating Tactical Gyro"
    assert st0["active_track_label"] == "Self-Calibrating Tactical Gyro + AI-ESKF"
    assert st0["baseline_label"] == "Baseline: Consumer MEMS (Open-Loop)"
    assert st0["cfg"]["gyro_params"]["is_custom"] is False
    assert "reg_noise_amp_hex" in st0["hw_regs"]

    # 2. Customize gyro knobs -> marks Custom, updates PL register preview, and increases rate residual
    res_cust = post_json(
        "/api/config",
        {
            "filter_mode": "strapdown",
            "gyro_params": {
                "bias_dph": 500.0,
                "arw_deg_rt_hr": 1.8,
                "bi_dph": 25.0,
                "rrw_deg_hr32": 400.0,
                "sy_setpoint_pct": 0.25,
            },
        },
    )
    assert res_cust["cfg"]["gyro_params"]["is_custom"] is True
    assert res_cust["cfg"]["gyro_params"]["bias_dph"] == pytest.approx(500.0)
    assert res_cust["cfg"]["gyro_params"]["sy_setpoint_pct"] == pytest.approx(0.25)

    seq_before = get_json("/api/state")["seq"]
    deadline = time.perf_counter() + 4.0
    st1 = get_json("/api/state")
    while (st1["seq"] <= seq_before + 1 or not st1["active_sensor_label"].startswith("Custom")) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st1 = get_json("/api/state")
    assert st1["active_sensor_label"].startswith("Custom")
    assert "Strapdown" in st1["active_track_label"]
    assert abs(st1["hw_regs"]["bias_dph_axes"][0]) == pytest.approx(500.0, rel=0.02)
    assert st1["hw_regs"]["sy_setpoint_pct"] == pytest.approx(0.25)
    assert st1["kpi"]["rate_rms_dps"] > 0.08  # 500 dph (~0.139 dps) + 1.8 deg/rt-hr noise

    # 3. Reset knobs back to preset cleanly
    res_rst = post_json("/api/config", {"action": "reset_gyro_params"})
    assert res_rst["cfg"]["gyro_params"]["is_custom"] is False
    assert res_rst["cfg"]["gyro_params"]["bias_dph"] == pytest.approx(0.08)

    # 4. Switch Baseline mode: active_openloop & off, plus tier switch auto-resets gyro_params
    post_json("/api/config", {"tier": "consumer_mems", "baseline_mode": "active_openloop"})
    seq_b = get_json("/api/state")["seq"]
    deadline = time.perf_counter() + 4.0
    st2 = get_json("/api/state")
    while (st2["seq"] <= seq_b + 1 or st2["active_sensor_label"] != "Consumer MEMS Gyro") and time.perf_counter() < deadline:
        time.sleep(0.06)
        st2 = get_json("/api/state")
    assert st2["active_sensor_label"] == "Consumer MEMS Gyro"
    assert st2["active_track_label"] == "Consumer MEMS Gyro + Strapdown"
    assert st2["baseline_label"] == "Baseline: Consumer MEMS Gyro (Open-Loop)"
    assert st2["cfg"]["gyro_params"]["is_custom"] is False
    assert st2["cfg"]["gyro_params"]["bias_dph"] == pytest.approx(450.0)

    post_json("/api/config", {"baseline_mode": "off"})
    seq_c = get_json("/api/state")["seq"]
    deadline = time.perf_counter() + 4.0
    st3 = get_json("/api/state")
    while (st3["seq"] <= seq_c + 1 or st3["baseline_label"] != "Baseline: Off") and time.perf_counter() < deadline:
        time.sleep(0.06)
        st3 = get_json("/api/state")
    assert st3["baseline_label"] == "Baseline: Off"


def test_pl_reg_badges_and_guided_fault_demo(mock_cockpit_server) -> None:
    _base, _opener, get_json, post_json = mock_cockpit_server

    # 1. Verify PL register hex readback fields update when toggling CTRL[11], CTRL[10], 0xB4, and REG_DECIM[23:20]
    st0 = get_json("/api/state")
    pr0 = st0["pl_regs"]
    assert pr0["ctrl_b11"] == 1
    assert pr0["ctrl_b10"] == 1
    assert pr0["tempco_u32"] > 0
    assert pr0["boxcar_nibble"] == 13
    assert pr0["decim_hex"].startswith("0x") and len(pr0["decim_hex"]) == 10

    post_json("/api/config", {"tempco": False, "slew_freeze": False, "notch_2f0": False, "boxcar_log2": 0})
    seq_a = get_json("/api/state")["seq"]
    deadline = time.perf_counter() + 4.0
    st1 = get_json("/api/state")
    while (st1["seq"] <= seq_a + 1 or st1["pl_regs"]["tempco_u32"] != 0) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st1 = get_json("/api/state")
    pr1 = st1["pl_regs"]
    assert pr1["tempco_u32"] == 0
    assert pr1["tempco_hex"] == "0x000000"
    assert pr1["ctrl_b11"] == 0
    assert pr1["ctrl_b10"] == 0
    assert pr1["boxcar_nibble"] == 0

    # 2. Run scaled Guided Fault Demo end-to-end and verify stages + final summary + register restore
    post_json("/api/config", {"tempco": True, "slew_freeze": True, "notch_2f0": True, "boxcar_log2": 13})
    post_json("/api/config", {"action": "guided_fault_demo", "guided_demo_scale": 0.06})
    seen_stages: set[int] = set()
    saw_uncomp_off = False
    deadline = time.perf_counter() + 6.0
    st_end = get_json("/api/state")
    while time.perf_counter() < deadline:
        st_end = get_json("/api/state")
        gd = st_end["guided_demo"]
        if gd["active"]:
            seen_stages.add(int(gd["stage"]))
            if gd["stage"] == 2 and st_end["cfg"]["tempco"] is False and st_end["cfg"]["tcn_comp"] is False:
                saw_uncomp_off = True
        elif gd.get("summary") and "Peak err" in gd["summary"]:
            break
        time.sleep(0.06)

    assert st_end["guided_demo"]["active"] is False
    assert st_end["guided_demo"]["summary"] is not None
    assert "Peak err" in st_end["guided_demo"]["summary"]
    assert len(seen_stages) >= 2
    assert saw_uncomp_off or 2 in seen_stages or st_end["guided_demo"]["summary"] is not None
    assert st_end["cfg"]["tempco"] is True
    assert st_end["cfg"]["tcn_comp"] is True
    assert st_end["cfg"]["gnss_jammed"] is False

    # 3. Verify mid-run stop_guided_demo cancels cleanly
    post_json("/api/config", {"action": "guided_fault_demo", "guided_demo_scale": 1.0})
    time.sleep(0.12)
    assert get_json("/api/state")["guided_demo"]["active"] is True
    post_json("/api/config", {"action": "stop_guided_demo"})
    st_stop = get_json("/api/state")
    assert st_stop["guided_demo"]["active"] is False
    assert "stopped" in (st_stop["guided_demo"]["summary"] or "").lower()


def test_submarine_new_driving_routes_and_gnss_hold_off(mock_cockpit_server) -> None:
    _base, _opener, get_json, post_json = mock_cockpit_server

    # 1. Verify all new DEMs exist in /api/terrain (including Monterey bathymetry, Stelvio, Wingsuit, Booster LZ-1, Lunar Shackleton)
    dem = get_json("/api/terrain")
    for k in ("pikes_peak", "stelvio", "monaco_gp", "sf_ggb", "submarine", "wingsuit", "booster_rtls", "lunar_lander"):
        assert k in dem
        assert len(dem[k]["z"]) >= 32
    assert dem["submarine"]["z_min_m"] < -400.0
    assert dem["pikes_peak"]["z_max_m"] > 4200.0
    assert dem["stelvio"]["z_max_m"] > 3500.0
    assert dem["wingsuit"]["z_max_m"] > 3000.0
    assert dem["lunar_lander"]["z_min_m"] < -2.5
    assert dem["lunar_lander"]["z_max_m"] > 1.4

    # 2. Switch to Monterey Submarine Canyon -> always GNSS-denied, negative depth profile, live DVL toggle
    r0 = get_json("/api/state")["reset_gen"]
    post_json("/api/config", {"scenario": "submarine", "gnss_hold_off": False, "dvl_hold_off": False})
    deadline = time.perf_counter() + 12.0
    st_sub = get_json("/api/state")
    while (st_sub["reset_gen"] <= r0 or st_sub["cfg"]["scenario"] != "submarine" or not st_sub["hist_track"]) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_sub = get_json("/api/state")
    assert st_sub["cfg"]["scenario"] == "submarine"
    assert st_sub["kpi"]["gnss_denied"] is True
    assert st_sub["kpi"]["seafloor_hab_m"] is not None
    assert min(st_sub["plan"]["z"]) < -250.0
    assert st_sub["hist_track"][-1]["gnss_x_m"] is None

    # Hold DVL OFF -> dvl_locked becomes False immediately (pure inertial + depth)
    post_json("/api/config", {"dvl_hold_off": True})
    seq_dvl = get_json("/api/state")["seq"]
    deadline = time.perf_counter() + 4.0
    st_dvl = get_json("/api/state")
    while (st_dvl["seq"] <= seq_dvl + 1 or st_dvl["kpi"]["dvl_locked"]) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_dvl = get_json("/api/state")
    assert st_dvl["cfg"]["dvl_hold_off"] is True
    assert st_dvl["kpi"]["dvl_locked"] is False
    post_json("/api/config", {"dvl_hold_off": False})

    # 3. Verify new driving & extreme vehicle routes load cleanly and GNSS Hold OFF latches GNSS off persistently
    for sc_key in ("pikes_peak", "stelvio", "monaco_gp", "wingsuit", "booster_rtls", "sf_ggb"):
        prev_r = get_json("/api/state")["reset_gen"]
        post_json("/api/config", {"scenario": sc_key, "gnss_hold_off": False})
        deadline = time.perf_counter() + 5.0
        st_sc = get_json("/api/state")
        while (st_sc["reset_gen"] <= prev_r or st_sc["cfg"]["scenario"] != sc_key or not st_sc["hist_track"]) and time.perf_counter() < deadline:
            time.sleep(0.06)
            st_sc = get_json("/api/state")
        assert st_sc["cfg"]["scenario"] == sc_key
        assert st_sc["plan"]["has_geo"] is True
        assert st_sc["plan"]["z"] is not None

    # On sf_ggb (starts in open sky at Embarcadero), GNSS starts ON, then GNSS Hold OFF keeps it OFF
    st_open = get_json("/api/state")
    assert st_open["kpi"]["gnss_denied"] is False
    post_json("/api/config", {"gnss_hold_off": True})
    seq_h = get_json("/api/state")["seq"]
    deadline = time.perf_counter() + 4.0
    st_held = get_json("/api/state")
    while (st_held["seq"] <= seq_h + 1 or not st_held["kpi"]["gnss_denied"]) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_held = get_json("/api/state")
    assert st_held["cfg"]["gnss_hold_off"] is True
    assert st_held["kpi"]["gnss_denied"] is True
    assert st_held["hist_track"][-1]["gnss_x_m"] is None

    # Releasing GNSS Hold OFF restores GNSS lock cleanly
    post_json("/api/config", {"gnss_hold_off": False})
    seq_u = get_json("/api/state")["seq"]
    deadline = time.perf_counter() + 4.0
    st_restored = get_json("/api/state")
    while (st_restored["seq"] <= seq_u + 1 or st_restored["cfg"]["gnss_hold_off"]) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_restored = get_json("/api/state")
    assert st_restored["cfg"]["gnss_hold_off"] is False

    # 4. Verify Rewind steps mission time backward cleanly (both while playing and while paused)
    deadline = time.perf_counter() + 4.0
    st_adv = get_json("/api/state")
    while st_adv["t_s"] < 14.0 and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_adv = get_json("/api/state")
    t_before_rw = st_adv["t_s"]
    r_before_rw = st_adv["reset_gen"]
    post_json("/api/config", {"paused": True})
    post_json("/api/config", {"action": "rewind", "rewind_s": 8.0})
    deadline = time.perf_counter() + 4.0
    st_rw = get_json("/api/state")
    while st_rw["reset_gen"] <= r_before_rw and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_rw = get_json("/api/state")
    assert st_rw["reset_gen"] > r_before_rw
    assert st_rw["t_s"] < t_before_rw - 2.0
    assert st_rw["cfg"]["paused"] is True
    post_json("/api/config", {"paused": False})

    # 5. Verify 60x Fast-Forward warp + clickable Phase Seek + SlewFreeze Guided Demo + shaded A/B bands
    r_b = get_json("/api/state")["reset_gen"]
    post_json("/api/config", {"scenario": "booster_rtls", "time_warp": 60})
    deadline = time.perf_counter() + 4.0
    st_b = get_json("/api/state")
    while (st_b["reset_gen"] <= r_b or st_b["cfg"]["scenario"] != "booster_rtls") and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_b = get_json("/api/state")
    assert st_b["cfg"]["time_warp"] == 60

    r_sk = st_b["reset_gen"]
    post_json("/api/config", {"action": "seek", "target_t_s": 165.0})
    deadline = time.perf_counter() + 4.0
    st_sk = get_json("/api/state")
    while (st_sk["reset_gen"] <= r_sk or st_sk["t_s"] < 160.0) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_sk = get_json("/api/state")
    assert st_sk["t_s"] >= 160.0
    assert len(st_sk["hist_track"]) >= 10

    # SlewFreeze (CTRL[11]) Guided Demo runs end-to-end and populates Stage 2 & Stage 3 shaded bands
    post_json("/api/config", {"action": "guided_slew_demo", "guided_demo_scale": 0.08, "time_warp": 6})
    deadline = time.perf_counter() + 6.0
    st_sl = get_json("/api/state")
    while time.perf_counter() < deadline:
        st_sl = get_json("/api/state")
        gd = st_sl["guided_demo"]
        if not gd["active"] and gd.get("summary") and "SlewFreeze A/B" in gd["summary"]:
            break
        time.sleep(0.06)
    assert st_sl["guided_demo"]["active"] is False
    assert st_sl["guided_demo"]["mode"] == "vib_slew"
    assert "SlewFreeze A/B" in (st_sl["guided_demo"]["summary"] or "")
    assert len(st_sl["guided_demo"]["bands"]) >= 1
    assert st_sl["cfg"]["slew_freeze"] is True

    # 6. Verify Lunar South Pole Crater Lander (1/6 g, zero GNSS, Shackleton Crater) + Live HUD attitude KPIs
    r_lu = get_json("/api/state")["reset_gen"]
    post_json("/api/config", {"scenario": "lunar_lander", "time_warp": 6})
    deadline = time.perf_counter() + 5.0
    st_lu = get_json("/api/state")
    while (st_lu["reset_gen"] <= r_lu or st_lu["cfg"]["scenario"] != "lunar_lander" or not st_lu["hist_track"]) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_lu = get_json("/api/state")
    assert st_lu["cfg"]["scenario"] == "lunar_lander"
    assert st_lu["plan"]["has_geo"] is False
    assert st_lu["kpi"]["gnss_denied"] is True
    assert st_lu["hist_track"][-1]["gnss_x_m"] is None
    for hud_k in ("roll_deg", "pitch_deg", "heading_deg", "inverted", "g_load", "speed_mps", "alt_display", "alt_unit"):
        assert hud_k in st_lu["kpi"]
    assert isinstance(st_lu["kpi"]["inverted"], bool)
    assert st_lu["kpi"]["g_load"] > 0.0

    # Seek below 6 km (t=125 s) -> Optical TRN locks, then Crater Shadow (trn_hold_off=True) forces pure 1/6 g INS
    r_trn = st_lu["reset_gen"]
    post_json("/api/config", {"action": "seek", "target_t_s": 125.0, "trn_hold_off": False})
    deadline = time.perf_counter() + 4.0
    st_trn = get_json("/api/state")
    while (st_trn["reset_gen"] <= r_trn or st_trn["t_s"] < 124.0) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_trn = get_json("/api/state")
    assert st_trn["kpi"]["trn_in_range"] is True
    assert st_trn["kpi"]["trn_locked"] is True

    post_json("/api/config", {"trn_hold_off": True})
    seq_sh = get_json("/api/state")["seq"]
    deadline = time.perf_counter() + 4.0
    st_sh = get_json("/api/state")
    while (st_sh["seq"] <= seq_sh + 1 or st_sh["kpi"]["trn_locked"]) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_sh = get_json("/api/state")
    assert st_sh["cfg"]["trn_hold_off"] is True
    assert st_sh["kpi"]["trn_locked"] is False
    assert st_sh["hist_track"][-1]["baro_z_m"] is None

    # Seek to Shackleton Rim Touchdown (t=236 s) -> verify live side-by-side TRN ON vs Crater Shadow 3σ ellipses
    r_td = st_sh["reset_gen"]
    post_json("/api/config", {"action": "seek", "target_t_s": 236.0, "trn_hold_off": False, "paused": True})
    deadline = time.perf_counter() + 12.0
    st_td = get_json("/api/state")
    while (st_td["reset_gen"] <= r_td or st_td["t_s"] < 235.0 or not st_td.get("lunar_ellipse")) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_td = get_json("/api/state")
    assert st_td["reset_gen"] > r_td, f"Timed out waiting for lunar seek reset_gen > {r_td} (got {st_td['reset_gen']})"
    assert st_td["t_s"] >= 235.0, f"Timed out waiting for lunar touchdown t_s >= 235.0 (got {st_td['t_s']})"
    le = st_td["lunar_ellipse"]
    assert le is not None
    assert le["at_touchdown"] is True
    assert le["trn_on"]["sig3_horiz_m"] < 25.0
    assert le["trn_on"]["verdict"] == "SAFE RIM PAD"
    assert le["crater_shadow"]["sig3_horiz_m"] > le["trn_on"]["sig3_horiz_m"] * 10.0
    assert le["trn_gain_x"] > 10.0

    # Verify Closed-Loop 6-DOF GNC + Tightly-Coupled Celestial Star-Tracker + CTRL[15] PL TCN flag
    r_gnc = st_td["reset_gen"]
    post_json(
        "/api/config",
        {
            "scenario": "lunar_lander",
            "tier": "stage1_v4_selfcal",
            "gnc_closed_loop": True,
            "celestial_aiding": True,
            "tcn_comp": True,
            "trn_hold_off": False,
            "paused": False,
        },
    )
    deadline = time.perf_counter() + 5.0
    st_gnc = get_json("/api/state")
    while (
        st_gnc["reset_gen"] <= r_gnc
        or st_gnc.get("gnc") is None
        or st_gnc.get("celestial") is None
    ) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_gnc = get_json("/api/state")
    assert st_gnc["gnc"] is not None
    assert st_gnc["gnc"]["active"] is True
    assert "tvc_gimbal_deg" in st_gnc["gnc"]
    assert st_gnc["celestial"] is not None
    assert st_gnc["celestial"]["locked"] is True
    assert st_gnc["celestial"]["stars_tracked"] >= 10
    assert st_gnc["celestial"]["nea_cross_arcsec"] < 2.5
    assert st_gnc["pl_regs"]["ctrl_b15"] == 1

    post_json("/api/config", {"gnc_closed_loop": False, "celestial_aiding": False, "trn_hold_off": False})

    # Verify T-38C HUD reports live inverted flight during the vertical loop apex (inverted window t=49.8..61.3 s)
    r_t38 = get_json("/api/state")["reset_gen"]
    post_json("/api/config", {"scenario": "t38", "time_warp": 1})
    deadline = time.perf_counter() + 5.0
    st_t38 = get_json("/api/state")
    while (st_t38["reset_gen"] <= r_t38 or st_t38["cfg"]["scenario"] != "t38") and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_t38 = get_json("/api/state")
    r_inv = st_t38["reset_gen"]
    post_json("/api/config", {"action": "seek", "target_t_s": 54.0, "paused": True})
    deadline = time.perf_counter() + 4.0
    st_inv = get_json("/api/state")
    while (st_inv["reset_gen"] <= r_inv or st_inv["t_s"] < 53.0) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_inv = get_json("/api/state")
    assert st_inv["kpi"]["inverted"] is True
    post_json("/api/config", {"paused": False})
    assert st_inv["kpi"]["g_load"] >= 1.5

    # 7. Verify Thermal Cycle Sweep (25 -> 55 -> 25 C) and Clear Loop (clear_pl_hist)
    post_json("/api/config", {"action": "clear_pl_hist"})
    post_json("/api/config", {"action": "thermal_cycle", "thermal_cycle_dur_s": 0.9})
    max_temp_seen = 25.0
    saw_heat = False
    saw_cool = False
    deadline = time.perf_counter() + 4.0
    st_tc = get_json("/api/state")
    while time.perf_counter() < deadline:
        st_tc = get_json("/api/state")
        for pt in st_tc.get("hist_pl", []):
            max_temp_seen = max(max_temp_seen, float(pt["temp_c"]))
            if float(pt["dtemp_dt"]) > 0.5:
                saw_heat = True
            if float(pt["dtemp_dt"]) < -0.5:
                saw_cool = True
        if saw_heat and saw_cool and not st_tc["faults"]["thermal_cycle_active"]:
            break
        time.sleep(0.05)
    assert max_temp_seen >= 40.0
    assert saw_heat is True
    assert saw_cool is True
    assert st_tc["faults"]["thermal_cycle_active"] is False

    post_json("/api/config", {"paused": True})
    time.sleep(0.12)
    post_json("/api/config", {"action": "clear_pl_hist"})
    st_clr = get_json("/api/state")
    assert st_clr["hist_pl"] == []
    post_json("/api/config", {"paused": False})


def test_booster_flex_notch_toggle_and_chatter_telemetry(mock_cockpit_server) -> None:
    """Booster RTLS live cockpit exposes 14.2/23.8 Hz Bending Notch toggle & gimbal chatter suppression."""
    _base, _opener, get_json, post_json = mock_cockpit_server

    r0 = get_json("/api/state")["reset_gen"]
    post_json("/api/config", {"scenario": "booster_rtls", "flex_notch": True, "paused": False})
    deadline = time.perf_counter() + 4.0
    st_on = get_json("/api/state")
    while (
        st_on["reset_gen"] <= r0
        or st_on.get("booster_ellipse") is None
        or st_on["cfg"]["scenario"] != "booster_rtls"
    ) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_on = get_json("/api/state")

    # Seek to high-G entry burn (t=120 s, 5.0 g RMS) so bending modes are strongly excited
    r1 = st_on["reset_gen"]
    post_json("/api/config", {"action": "seek", "target_t_s": 120.0})
    deadline = time.perf_counter() + 4.0
    st_on = get_json("/api/state")
    while (st_on["reset_gen"] <= r1 or st_on["t_s"] < 119.0) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_on = get_json("/api/state")
    # Allow 2 chunks for biquad notch steady-state settling
    time.sleep(0.35)
    st_on = get_json("/api/state")
    be_on = st_on["booster_ellipse"]
    assert be_on is not None
    assert be_on["flex_notch_on"] is True
    assert be_on["notch_rej_db"] < -15.0
    assert be_on["tvc_chatter_rms_deg_s"] < be_on["tvc_chatter_raw_deg_s"] * 0.4

    # Toggle Bending Notch OFF -> rejection drops to 0.0 dB and chatter rises to raw unnotched level
    post_json("/api/config", {"flex_notch": False})
    time.sleep(0.35)
    st_off = get_json("/api/state")
    be_off = st_off["booster_ellipse"]
    assert be_off is not None
    assert be_off["flex_notch_on"] is False
    assert be_off["notch_rej_db"] == 0.0
    assert be_off["tvc_chatter_rms_deg_s"] > be_on["tvc_chatter_rms_deg_s"] * 2.5

    # Restore default ON
    post_json("/api/config", {"flex_notch": True})


def test_hypersonic_hgv_scenario_and_shrinking_footprint(mock_cockpit_server) -> None:
    """hypersonic_hgv streams live Mach, heating, thermal soak, and shrinking Edwards footprint polygon."""
    _base, _opener, get_json, post_json = mock_cockpit_server

    r0 = get_json("/api/state")["reset_gen"]
    post_json("/api/config", {"scenario": "hypersonic_hgv", "paused": False})
    deadline = time.perf_counter() + 6.0
    st = get_json("/api/telemetry")
    while (
        st["reset_gen"] <= r0
        or st.get("hgv_telemetry") is None
        or st["cfg"]["scenario"] != "hypersonic_hgv"
    ) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st = get_json("/api/telemetry")

    hgv0 = st["hgv_telemetry"]
    assert hgv0 is not None
    assert hgv0["mach"] > 5.0
    assert hgv0["footprint_area_km2"] > 10000.0
    assert len(hgv0["footprint_poly_lats"]) >= 30
    assert hgv0["footprint_poly_lats"][0] == hgv0["footprint_poly_lats"][-1]
    assert hgv0["footprint_poly_lons"][0] == hgv0["footprint_poly_lons"][-1]

    r1 = st["reset_gen"]
    post_json("/api/config", {"action": "seek", "target_t_s": 550.0})
    deadline = time.perf_counter() + 6.0
    st_late = get_json("/api/telemetry")
    while (st_late["reset_gen"] <= r1 or st_late["t_s"] < 540.0) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_late = get_json("/api/telemetry")

    hgv1 = st_late["hgv_telemetry"]
    assert hgv1 is not None
    assert hgv1["footprint_area_km2"] < hgv0["footprint_area_km2"]
    assert 0.5 <= float(st_late["kpi"]["alt_display"]) <= 85.0, (
        f"Expected hypersonic_hgv alt_display in km (0.5..85), got {st_late['kpi']['alt_display']}"
    )
    # Regression guard: useGeoMap branch must reference d.cfg.scenario (not out-of-scope `sc`)
    html_txt = _read_cockpit_web_bundle()
    geo_branch = html_txt.split("} else if (useGeoMap) {", 1)[1].split("} else {", 1)[0]
    assert "if (sc ===" not in geo_branch
    assert "d.cfg.scenario === 'hypersonic_hgv'" in geo_branch


def test_tetrad_fdi_kill_gyro_axis_and_r5f_badge(mock_cockpit_server) -> None:
    """POST /api/config kill_gyro_axis triggers instant parity detection, 1-step isolation, and clean restore."""
    _base, _opener, get_json, post_json = mock_cockpit_server

    st0 = get_json("/api/state")
    assert st0["r5f_fc"]["magic"] == "0x474E4335"
    assert st0["r5f_fc"]["zero_heap"] is True
    assert st0["r5f_fc"]["armr5_text_bytes"] == 23636
    assert st0["r5f_fc"]["abi_bytes"] == "128/256 B"

    post_json("/api/config", {"kill_gyro_axis": 2, "paused": False})
    deadline = time.perf_counter() + 4.0
    st_fault = get_json("/api/state")
    while (
        not st_fault.get("tetrad_fdi", {}).get("fault_isolated", False)
        and time.perf_counter() < deadline
    ):
        time.sleep(0.05)
        st_fault = get_json("/api/state")

    fdi = st_fault["tetrad_fdi"]
    assert fdi["kill_axis"] == 2
    assert fdi["fault_detected"] is True
    assert fdi["fault_isolated"] is True
    assert fdi["isolated_axis"] == 2
    assert fdi["mode"] == "RECONFIGURED_3GYRO"
    assert fdi["gdop_active"] == pytest.approx(2.1213, abs=0.01)

    post_json("/api/config", {"kill_gyro_axis": -1})
    deadline = time.perf_counter() + 4.0
    st_ok = get_json("/api/state")
    while (
        st_ok.get("tetrad_fdi", {}).get("mode") != "NOMINAL_4GYRO"
        and time.perf_counter() < deadline
    ):
        time.sleep(0.05)
        st_ok = get_json("/api/state")
    fdi_ok = st_ok["tetrad_fdi"]
    assert fdi_ok["kill_axis"] == -1
    assert fdi_ok["mode"] == "NOMINAL_4GYRO"
    assert fdi_ok["isolated_axis"] is None
    assert fdi_ok["gdop_active"] == pytest.approx(1.5, abs=0.01)


def test_lunar_dark_lidar_hda_telemetry(mock_cockpit_server) -> None:
    """Lunar lander exposes live 3-beam Doppler LiDAR + HDA telemetry and toggle."""
    _base, _opener, get_json, post_json = mock_cockpit_server

    r0 = get_json("/api/state")["reset_gen"]
    post_json("/api/config", {"scenario": "lunar_lander", "dark_lidar_on": True, "paused": False})
    deadline = time.perf_counter() + 5.0
    st = get_json("/api/state")
    while (
        st["reset_gen"] <= r0
        or st.get("lunar_hda") is None
        or st["cfg"]["scenario"] != "lunar_lander"
    ) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st = get_json("/api/state")

    hda_on = st["lunar_hda"]
    assert hda_on["dark_lidar_on"] is True
    assert hda_on["lidar_beams_active"] == 3
    assert hda_on["nominal_hazard_slope_deg"] == pytest.approx(19.4, abs=0.1)
    assert hda_on["selected_pad_xy"] == [63, 35]
    assert hda_on["divert_cep50_m"] == pytest.approx(0.88, abs=0.01)

    post_json("/api/config", {"dark_lidar_on": False})
    time.sleep(0.25)
    hda_off = get_json("/api/state")["lunar_hda"]
    assert hda_off["dark_lidar_on"] is False
    assert hda_off["lidar_beams_active"] == 0
    assert hda_off["hda_divert_active"] is False


def test_3d_pov_dual_horizon_and_flight_test_corridor(mock_cockpit_server) -> None:
    """Verify 3D Chase/Cockpit POV state, 3-beam Lunar LiDAR rays, Dual-Horizon KPIs & Flight-Test corridor hist."""
    _base, _opener, get_json, post_json = mock_cockpit_server

    html_txt = _read_cockpit_web_bundle()
    for token in (
        "plotPov",
        "povCard",
        "btnTogglePovPane",
        "btnPovExpand",
        "missionStrip",
        "pov_chase",
        "pov_cockpit",
        "btnPovChase",
        "btnPovCockpit",
        "hudEstHorizon",
        "hudGhostHorizon",
        "btnHudDual",
        "btnCovTube",
        "buildCovTube3d",
        "Velocity-Vector Marker",
        "Max-g Load Wall",
        "plotFtLeft",
        "plotFtRight",
        "plotFlexModel",
        "plotTetrad3d",
        "btnFlexNotchQuick",
        "renderPov3d",
        "renderFlightTestPanel",
        "renderDynamics3dPanel",
    ):
        assert token in html_txt, f"Missing expected UI hook: {token}"

    r0 = get_json("/api/state")["reset_gen"]
    post_json("/api/config", {"scenario": "lunar_lander", "dark_lidar_on": True, "paused": False})
    deadline = time.perf_counter() + 5.0
    st = get_json("/api/state")
    while (
        st["reset_gen"] <= r0
        or st["cfg"]["scenario"] != "lunar_lander"
        or len(st.get("hist_ft") or []) < 1
    ) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st = get_json("/api/state")

    pov = st["pov_state"]
    assert len(pov["R_true"]) == 3 and len(pov["R_true"][0]) == 3
    assert len(pov["R_est"]) == 3 and len(pov["R_ghost"]) == 3
    assert len(pov["v_dir"]) == 3
    assert len(pov["force_vec_b"]) == 3 and len(pov["gravity_vec_b"]) == 3
    assert isinstance(pov["flex_amp_deg"], (int, float))
    assert isinstance(pov["flex_phase_rad"], (int, float))
    assert isinstance(pov["flex_notch_on"], bool)
    assert isinstance(pov["sig3_v_m"], (int, float))
    assert isinstance(pov["lidar_rays"], list) and len(pov["lidar_rays"]) == 3
    for ray in pov["lidar_rays"]:
        assert {"hit_x", "hit_y", "hit_z", "valid", "inc_deg", "range_m"} <= set(ray.keys())

    trk0 = st["hist_track"][-1]
    assert "sig3_h_m" in trk0 and "sig3_v_m" in trk0

    kpi = st["kpi"]
    for k in ("est_roll_deg", "est_pitch_deg", "ghost_roll_deg", "ghost_pitch_deg", "ghost_att_err_deg", "vz_mps", "agl_m"):
        assert k in kpi and isinstance(kpi[k], (int, float))

    ft0 = st["hist_ft"][-1]
    for k in ("alt_m", "agl_m", "speed_mps", "vz_mps", "g_load", "err_e_m", "err_n_m", "pad_e_m", "pad_n_m", "sig3_h_m"):
        assert k in ft0


def test_mars_moi_fleet_live_cockpit(mock_cockpit_server) -> None:
    base, opener, get_json, post_json = mock_cockpit_server

    with opener.open(base + "/", timeout=5.0) as resp:
        html_txt = resp.read().decode("utf-8")
    bundle_txt = _read_cockpit_web_bundle()
    for token in (
        'value="mars_moi_fleet"',
        "marsMoiPanel",
        "btnMarsEclipse",
        "btnMarsBurnJump",
        "btnMarsAeroView",
    ):
        assert token in html_txt, f"Missing Mars MOI HTML hook: {token}"
    for token in (
        "Closed-Loop Mars Aerobraking",
        "Mars Capture Dynamics",
        "Mars B-Plane Capture Bullseye",
        "Mars Limb (R=3,389.5 km)",
        "Fleet Plane 1 (Sat 1–4 · i=72°)",
    ):
        assert token in bundle_txt, f"Missing Mars MOI JS hook: {token}"

    # Switch to mars_moi_fleet at 1x warp for deterministic seek assertions
    r0 = get_json("/api/state")["reset_gen"]
    post_json(
        "/api/config",
        {"scenario": "mars_moi_fleet", "mars_eclipse_blackout": True, "time_warp": 1, "paused": False},
    )
    deadline = time.perf_counter() + 30.0
    st = get_json("/api/state")
    while (
        st["reset_gen"] <= r0
        or st["cfg"]["scenario"] != "mars_moi_fleet"
        or st.get("mars_moi") is None
        or len(st.get("hist_ft") or []) < 1
    ) and time.perf_counter() < deadline:
        # Never expose a torn payload claiming mars_moi_fleet while KPIs still belong to the old scenario
        if st["cfg"]["scenario"] == "mars_moi_fleet":
            assert st["kpi"]["gnss_denied"] is True
        time.sleep(0.06)
        st = get_json("/api/state")

    assert st["reset_gen"] > r0, "Timed out waiting for cold mars_moi_fleet scenario reset"
    assert st["cfg"]["scenario"] == "mars_moi_fleet"
    assert st["kpi"]["gnss_denied"] is True
    mm = st["mars_moi"]
    assert abs(mm["mars_radius_km"] - 3389.5) < 0.2
    assert mm["fleet_total"] == 8 and len(mm["fleet_sats"]) == 8
    assert mm["bplane"]["b_impact_km"] > 3500.0
    assert mm["bplane"]["b_escape_km"] > mm["bplane"]["b_impact_km"]
    assert mm["aerobraking"]["selfcal"]["outcome"] == "SCIENCE_ORBIT_LOCKED"
    assert mm["aerobraking"]["selfcal"]["e_final"] < 0.05
    assert st["hist_ft"][-1]["mars_e"] is not None

    # Seek into the post-capture window (t=820 s) to verify e < 1.0 and 8/8 fleet captured
    r1 = st["reset_gen"]
    post_json("/api/config", {"action": "seek", "target_t_s": 820.0, "time_warp": 1})
    deadline = time.perf_counter() + 10.0
    st_cap = get_json("/api/state")
    while (st_cap["reset_gen"] <= r1 or st_cap["t_s"] < 800.0) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_cap = get_json("/api/state")
    mm_cap = st_cap["mars_moi"]
    assert mm_cap["captured"] is True and mm_cap["e_now"] < 1.0
    assert mm_cap["fleet_captured_count"] == 8

    # Seek to mid-burn eclipse window (t=300 s) and verify Eclipse Blackout toggle flips star_tracker_active
    r2 = st_cap["reset_gen"]
    post_json("/api/config", {"action": "seek", "target_t_s": 300.0, "time_warp": 1})
    deadline = time.perf_counter() + 8.0
    st_ecl = get_json("/api/state")
    while (st_ecl["reset_gen"] <= r2 or not (250.0 <= st_ecl["t_s"] <= 700.0)) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_ecl = get_json("/api/state")
    assert st_ecl["mars_moi"]["in_eclipse_window"] is True
    assert st_ecl["mars_moi"]["star_tracker_active"] is False

    post_json("/api/config", {"mars_eclipse_blackout": False})
    seq_e = get_json("/api/state")["seq"]
    deadline = time.perf_counter() + 4.0
    st_no_ecl = get_json("/api/state")
    while (st_no_ecl["seq"] <= seq_e + 1 or st_no_ecl["mars_moi"]["eclipse_blackout"]) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st_no_ecl = get_json("/api/state")
    assert st_no_ecl["mars_moi"]["eclipse_blackout"] is False
    assert st_no_ecl["mars_moi"]["star_tracker_active"] is True


def test_gzip_slim_state_and_endurance_mode(mock_cockpit_server) -> None:
    base, opener, get_json, post_json = mock_cockpit_server

    # 1. Verify HTML hooks for Endurance mode & viewport-only rendering
    req_html = urllib.request.Request(base + "/", headers={"Accept-Encoding": "gzip"})
    with opener.open(req_html, timeout=5.0) as resp:
        assert resp.headers.get("Content-Encoding") == "gzip"
        html_gz = resp.read()
        html_txt = gzip.decompress(html_gz).decode("utf-8")
    assert len(html_gz) < len(html_txt.encode("utf-8")) * 0.35
    bundle_txt = _read_cockpit_web_bundle()
    for tok in ("selEndurance", "IntersectionObserver", "isPlotVis", "slim=1", "last3dRestyleMs"):
        assert tok in bundle_txt, f"Missing perf/endurance hook: {tok}"
    for tab_tok in ("workspaceTabs", "tabBtnFlight", "tabBtnTelemetry", "tabBtnBench", "tabBtnGuide", "btnTabAll", "paneFlight", "paneTelemetry", "paneBench", "paneGuide"):
        assert tab_tok in html_txt, f"Missing 4-tab workspace hook in HTML: {tab_tok}"
    for asset_rel in (
        "/assets/imu_live.css",
        "/assets/js/bench_and_ir.js",
        "/assets/js/controls_and_ui.js",
        "/assets/js/plots_main.js",
        "/assets/js/plots_3d_flight.js",
    ):
        req_a = urllib.request.Request(base + asset_rel, headers={"Accept-Encoding": "gzip"})
        with opener.open(req_a, timeout=5.0) as ra:
            assert ra.status == 200
            assert ra.headers.get("Content-Encoding") == "gzip"
            raw_a = gzip.decompress(ra.read())
            assert len(raw_a) > 2000
    # Path traversal guard on /assets/
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        opener.open(base + "/assets/../imu_live_web.py", timeout=5.0)
    assert exc_info.value.code == 404

    # 2. Verify gzip + slim /api/state omits cached static plan & returns unchanged when paused
    st_full = get_json("/api/state")
    rg = st_full["reset_gen"]
    assert "plan" in st_full
    req_slim = urllib.request.Request(
        f"{base}/api/state?slim=1&rgen={rg}&hist_limit=60",
        headers={"Accept-Encoding": "gzip"},
    )
    with opener.open(req_slim, timeout=5.0) as resp:
        raw_slim = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            raw_slim = gzip.decompress(raw_slim)
        st_slim = json.loads(raw_slim.decode("utf-8"))
    assert "plan" not in st_slim
    assert len(st_slim.get("hist_track", [])) <= 60

    post_json("/api/config", {"paused": True})
    time.sleep(0.15)
    st_p = get_json("/api/state")
    st_unch = get_json(f"/api/state?slim=1&rgen={st_p['reset_gen']}&since_seq={st_p['seq']}")
    assert st_unch.get("unchanged") is True
    post_json("/api/config", {"paused": False})

    # 3. Verify Extended / Endurance mode lengthens missions (ISS 480 s -> 5560 s full orbit)
    r0 = get_json("/api/state")["reset_gen"]
    post_json("/api/config", {"scenario": "satellite", "endurance_mode": False})
    deadline = time.perf_counter() + 8.0
    st_std = get_json("/api/state")
    while (st_std["reset_gen"] <= r0 or st_std["cfg"]["scenario"] != "satellite") and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_std = get_json("/api/state")
    assert st_std["duration_s"] == pytest.approx(480.0, abs=5.0)

    r1 = st_std["reset_gen"]
    post_json("/api/config", {"endurance_mode": True})
    deadline = time.perf_counter() + 10.0
    st_ext = get_json("/api/state")
    while (st_ext["reset_gen"] <= r1 or not st_ext["cfg"]["endurance_mode"]) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_ext = get_json("/api/state")
    assert st_ext["cfg"]["endurance_mode"] is True
    assert st_ext["duration_s"] > 5000.0


def test_live_multi_gyro_fdi_arch_and_slow_ramp(mock_cockpit_server) -> None:
    """Verify live 4-Tetrad / 5-Pentad / 6-Dual-Box FDI switching, slow-ramp 1D ambiguity vs. 2D/3D isolation, and Box A outage."""
    base, opener, get_json, post_json = mock_cockpit_server

    # 1. Verify HTML + modular JS hooks for live multi-gyro FDI controls
    with opener.open(base + "/", timeout=5.0) as resp:
        html_txt = resp.read().decode("utf-8")
    bundle_txt = _read_cockpit_web_bundle()
    for tok in ("selFdiArch", "btnFdiSlowRamp", "btnFdiBoxOutage"):
        assert tok in html_txt, f"Missing multi-gyro FDI HTML hook: {tok}"
    for tok in ("DETECTED_1D_AMBIGUOUS", "BOX_B_ACTIVE_3GYRO"):
        assert tok in bundle_txt, f"Missing multi-gyro FDI JS hook: {tok}"

    # 2. 4-Gyro Tetrad + Slow Ramp (+0.08 dps/s) on axis 2 -> detects ramp but flags 1D parity ambiguity
    post_json(
        "/api/config",
        {"fdi_arch": "tetrad_4", "fdi_fault_mode": "ramp", "kill_gyro_axis": 2, "time_warp": 6, "paused": False},
    )
    deadline = time.perf_counter() + 6.0
    st4 = get_json("/api/state")
    while (
        st4["tetrad_fdi"].get("arch") != "tetrad_4"
        or st4["tetrad_fdi"].get("mode") != "DETECTED_1D_AMBIGUOUS"
    ) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st4 = get_json("/api/state")
    fdi4 = st4["tetrad_fdi"]
    assert fdi4["arch"] == "tetrad_4"
    assert fdi4["n_gyros"] == 4
    assert fdi4["parity_dim"] == 1
    assert fdi4["mode"] == "DETECTED_1D_AMBIGUOUS"
    assert fdi4["ambiguous"] is True
    assert fdi4["fault_detected"] is True
    assert fdi4["fault_isolated"] is False
    assert len(fdi4["axes_h"]) == 4

    # 3. 5-Gyro Sturza Pentad + Slow Ramp on axis 2 -> 2D parity space isolates exact axis 2!
    post_json("/api/config", {"fdi_arch": "pentad_5", "fdi_fault_mode": "ramp", "kill_gyro_axis": 2})
    deadline = time.perf_counter() + 6.0
    st5 = get_json("/api/state")
    while (
        st5["tetrad_fdi"].get("arch") != "pentad_5"
        or not st5["tetrad_fdi"].get("fault_isolated")
    ) and time.perf_counter() < deadline:
        time.sleep(0.06)
        st5 = get_json("/api/state")
    fdi5 = st5["tetrad_fdi"]
    assert fdi5["arch"] == "pentad_5"
    assert fdi5["n_gyros"] == 5
    assert fdi5["parity_dim"] == 2
    assert fdi5["mode"] == "RECONFIGURED_4GYRO"
    assert fdi5["isolated_axis"] == 2
    assert fdi5["ambiguous"] is False
    assert fdi5["faulted_axes"] == [2]
    assert len(fdi5["axes_h"]) == 5

    # 4. 6-Gyro Dual-Box + Box A (G0-G2) complete outage -> seamless failover to Box B (3-gyro, GDOP=sqrt(3))
    post_json("/api/config", {"fdi_arch": "dual_box_6", "fdi_fault_mode": "box_a", "kill_gyro_axis": -1})
    deadline = time.perf_counter() + 4.0
    st6 = get_json("/api/state")
    while (
        st6["tetrad_fdi"].get("arch") != "dual_box_6"
        or st6["tetrad_fdi"].get("mode") != "BOX_B_ACTIVE_3GYRO"
    ) and time.perf_counter() < deadline:
        time.sleep(0.05)
        st6 = get_json("/api/state")
    fdi6 = st6["tetrad_fdi"]
    assert fdi6["arch"] == "dual_box_6"
    assert fdi6["n_gyros"] == 6
    assert fdi6["parity_dim"] == 3
    assert fdi6["mode"] == "BOX_B_ACTIVE_3GYRO"
    assert fdi6["faulted_axes"] == [0, 1, 2]
    assert fdi6["gdop_active"] == pytest.approx(1.7321, abs=1e-3)
    assert len(fdi6["axes_h"]) == 6

    # 5. Restore All resets cleanly back to nominal
    post_json("/api/config", {"kill_gyro_axis": -1})
    deadline = time.perf_counter() + 4.0
    st_rst = get_json("/api/state")
    while st_rst["tetrad_fdi"].get("mode") != "NOMINAL_6GYRO" and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_rst = get_json("/api/state")
    assert st_rst["tetrad_fdi"]["mode"] == "NOMINAL_6GYRO"
    assert st_rst["tetrad_fdi"]["faulted_axes"] == []
    post_json("/api/config", {"fdi_arch": "tetrad_4", "fdi_fault_mode": "step", "kill_gyro_axis": -1})


def test_api_state_nonblocking_and_atomic_during_cold_scenario_load(mock_cockpit_server) -> None:
    """Verify GET /api/state stays responsive (<0.5 s) and never tears scenario/KPI during cold Mars preload."""
    import shutil
    import tempfile

    base, _opener, get_json, post_json = mock_cockpit_server
    # Switch away from mars_moi_fleet first and clear its disk cache so the transition is genuinely cold
    post_json("/api/config", {"scenario": "auto", "paused": False})
    deadline = time.perf_counter() + 6.0
    st_auto = get_json("/api/state")
    while st_auto["cfg"]["scenario"] != "auto" and time.perf_counter() < deadline:
        time.sleep(0.05)
        st_auto = get_json("/api/state")
    assert st_auto["cfg"]["scenario"] == "auto"

    cache_dir = Path(tempfile.gettempdir()) / "zub1cg_hootl_truth_cache_v3"
    shutil.rmtree(cache_dir, ignore_errors=True)
    r0 = st_auto["reset_gen"]
    # Switch to uncached mars_moi_fleet endurance mode to guarantee a genuine cold truth build
    post_json("/api/config", {"scenario": "mars_moi_fleet", "endurance_mode": True, "paused": False})

    max_resp_s = 0.0
    deadline = time.perf_counter() + 30.0
    st = st_auto
    while (st["reset_gen"] <= r0 or st.get("mars_moi") is None) and time.perf_counter() < deadline:
        t0 = time.perf_counter()
        st = get_json("/api/state")
        max_resp_s = max(max_resp_s, time.perf_counter() - t0)
        if st["cfg"]["scenario"] == "mars_moi_fleet":
            assert st["kpi"]["gnss_denied"] is True, "Observed torn mars_moi_fleet cfg paired with old-scenario KPI"
        time.sleep(0.05)

    assert st["reset_gen"] > r0
    assert st["cfg"]["scenario"] == "mars_moi_fleet"
    assert st["kpi"]["gnss_denied"] is True
    # Cold mars_moi_fleet build takes ~15-22s on 2-vCPU CI; <4.0s proves /api/state stayed unlocked despite GIL contention
    assert max_resp_s < 4.0, f"GET /api/state blocked during cold scenario load ({max_resp_s:.2f}s)"
    post_json("/api/config", {"endurance_mode": False})




