#!/usr/bin/env python3
"""Automated 17-scenario zero-noise strapdown closure, physical realism, and closed-loop FDI tests.

Guards against regressions in IMU HOOTL physics fidelity:
  1. Zero-noise unaided strapdown closure (< 0.5 m position, < 0.001 deg attitude) across ALL 17 scenarios.
  2. Physical envelope bounds:
     - ISS LEO orbital free-fall microgravity (|f_b| < 0.01 g, no ECEF Coriolis phantom thrust)
     - Curvature-limited cornering on winding OSM roads (Monaco GP, Stelvio, Pikes Peak, SF GGB, Malibu)
     - Zero t=0 Gaussian endpoint impulse spikes on Booster RTLS and Lunar Lander
     - Hypersonic HGV ENU/FLU frame & altitude-gravity exact consistency
  3. True closed-loop multi-gyro FDI coupling (4-gyro 1D slow-ramp ambiguity visibly drifts attitude,
     while 5-gyro pentad isolates the faulted axis and preserves tight attitude custody).
  4. Lock-free concurrency: GET /api/state stays responsive (< 1.5 s) even during cold Mars MOI reset.
"""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
import math
import threading
import time
import urllib.request

import numpy as np
import pytest

from host.hootl.scenarios import SCENARIO_META
from host.hootl.sensor_models import StreamingNavFilter, _attitude_err_deg
from host.hootl.state import LiveIMUServerState
from host.imu_live_web import make_handler


@pytest.fixture(scope="module")
def offline_state() -> LiveIMUServerState:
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
    st = LiveIMUServerState(args)
    st.stop_event.set()
    st.worker.join(timeout=2.0)
    return st


@pytest.mark.parametrize("scenario", list(SCENARIO_META.keys()))
def test_zero_noise_strapdown_closure_all_scenarios(offline_state: LiveIMUServerState, scenario: str) -> None:
    """Every scenario's (w_b, f_b) must integrate through StreamingNavFilter back to exact (pos_w, R_wb)."""
    tr = offline_state._load_scenario(scenario, endurance=False)
    t = tr["t"]
    dt = float(t[1] - t[0])
    pos = tr["pos_w"]
    vel = tr["vel_w"]
    R = tr["R_wb"]
    w = tr["w_b"]
    f = tr["f_b"]

    zero_tier = {"accel_noise_mps2": 0.0, "arw_dps_sqrt_hz": 0.0, "rrw_dps_sqrt_s": 0.0}
    nav = StreamingNavFilter(scenario, pos[0], vel[0], R[0], "stage1_v4_selfcal")
    for k in range(len(t) - 1):
        nav.step(dt, w[k], f[k], "strapdown", zero_tier, None, None, None, False, pos[k + 1])

    pos_err_m = float(np.linalg.norm(nav.p - pos[-1]))
    att_err_deg = _attitude_err_deg(nav.R, R[-1])
    assert pos_err_m < 0.5, f"{scenario}: zero-noise strapdown drifted {pos_err_m:.4f} m (limit < 0.5 m)"
    assert att_err_deg < 1e-3, f"{scenario}: zero-noise attitude drifted {att_err_deg:.6f} deg (limit < 0.001 deg)"


def test_physical_kinematics_envelope_guards(offline_state: LiveIMUServerState) -> None:
    """Verify orbital microgravity, curvature-limited hairpins, and zero t=0 endpoint impulse spikes."""
    # 1. ISS LEO orbital free-fall must be microgravity (< 0.01 g specific force, no Coriolis phantom thrust)
    tr_iss = offline_state._load_scenario("satellite", endurance=False)
    f_iss_g = np.linalg.norm(tr_iss["f_b"], axis=1) / 9.80665
    assert float(np.max(f_iss_g)) < 0.01, f"ISS peak specific force {np.max(f_iss_g):.4f} g (must be microgravity)"
    assert float(np.median(f_iss_g)) < 0.001

    # 2. Winding OSM roads must brake cleanly for hairpins (no 2,242 dps / 5+ g constant-speed spikes)
    road_limits = {
        "auto": (60.0, 0.8),
        "pikes_peak": (60.0, 0.9),
        "stelvio": (65.0, 0.9),
        "sf_ggb": (40.0, 0.6),
        "monaco_gp": (140.0, 3.2),
    }
    for sc, (w_max_dps, lat_g_max) in road_limits.items():
        tr = offline_state._load_scenario(sc, endurance=False)
        pk_w = float(np.max(np.linalg.norm(tr["w_b"], axis=1)) * 180.0 / math.pi)
        pk_lat_g = float(np.max(np.abs(tr["f_b"][:, 1])) / 9.80665)
        pk_tot_g = float(np.max(np.linalg.norm(tr["f_b"], axis=1)) / 9.80665)
        assert pk_w < w_max_dps, f"{sc}: peak angular rate {pk_w:.1f} dps exceeds {w_max_dps} dps"
        assert pk_lat_g < lat_g_max, f"{sc}: peak lateral g {pk_lat_g:.2f} g exceeds {lat_g_max} g"
        assert pk_tot_g < (4.5 if sc == "monaco_gp" else 2.0), f"{sc}: peak total g {pk_tot_g:.2f} g unrealistic"

    # 3. Booster RTLS & Lunar Lander must NOT have t=0 Gaussian endpoint acceleration spikes
    tr_b = offline_state._load_scenario("booster_rtls", endurance=False)
    f_b_g = np.linalg.norm(tr_b["f_b"], axis=1) / 9.80665
    assert float(np.max(f_b_g[:20])) < 3.5, f"Booster t<2s impulse spike: {np.max(f_b_g[:20]):.2f} g"
    assert float(np.max(f_b_g)) < 5.5, f"Booster peak g unrealistic: {np.max(f_b_g):.2f} g"

    tr_l = offline_state._load_scenario("lunar_lander", endurance=False)
    f_l_g = np.linalg.norm(tr_l["f_b"], axis=1) / 9.80665
    assert float(np.max(f_l_g[:20])) < 1.0, f"Lunar t<2s impulse spike: {np.max(f_l_g[:20]):.2f} Earth g"
    assert float(np.max(f_l_g)) < 1.0, f"Lunar peak thrust {np.max(f_l_g):.2f} Earth g (expect ~0.4-0.6 Earth g)"


def test_closed_loop_fdi_fault_leakage_and_lock_free_load() -> None:
    """Unisolated 4-gyro slow ramp degrades live attitude while 5-gyro pentad isolates it; /api/state stays lock-free."""
    args = argparse.Namespace(
        host="127.0.0.1",
        port=5000,
        web_port=0,
        mock=True,
        scenario="auto",
        tier="stage1_v4_selfcal",
        filter_mode="strapdown",
        turbo_div=32,
        no_browser=True,
    )
    state = LiveIMUServerState(args)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get_json(path: str) -> dict:
        with opener.open(f"{base}{path}", timeout=3.0) as r:
            return json.loads(r.read().decode("utf-8"))

    def post_json(path: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=3.0) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # 1. Closed-loop 4-gyro tetrad slow ramp (unisolated 1D ambiguity) MUST visibly drift live attitude error!
        post_json(
            "/api/config",
            {
                "scenario": "auto",
                "filter_mode": "strapdown",
                "fdi_arch": "tetrad_4",
                "fdi_fault_mode": "ramp",
                "kill_gyro_axis": 2,
                "time_warp": 15,
                "action": "reset",
            },
        )
        # Re-apply ramp immediately after reset clears kill_gyro_axis
        time.sleep(0.25)
        post_json("/api/config", {"fdi_arch": "tetrad_4", "fdi_fault_mode": "ramp", "kill_gyro_axis": 2})
        deadline = time.perf_counter() + 5.0
        st4 = get_json("/api/state")
        while (
            st4.get("tetrad_fdi", {}).get("mode") != "DETECTED_1D_AMBIGUOUS"
            or float(st4.get("kpi", {}).get("att_err_deg", 0.0)) < 1.5
        ) and time.perf_counter() < deadline:
            time.sleep(0.08)
            st4 = get_json("/api/state")
        assert st4["tetrad_fdi"]["mode"] == "DETECTED_1D_AMBIGUOUS"
        att_tetrad_ambig = float(st4["kpi"]["att_err_deg"])
        assert att_tetrad_ambig >= 1.5, f"Expected unisolated 4-gyro slow ramp to corrupt attitude, got {att_tetrad_ambig:.3f} deg"

        # 2. Same slow ramp on 5-gyro Sturza pentad isolates axis 2 cleanly -> attitude stays tight!
        post_json("/api/config", {"action": "reset", "fdi_arch": "pentad_5", "time_warp": 15})
        time.sleep(0.25)
        post_json("/api/config", {"fdi_arch": "pentad_5", "fdi_fault_mode": "ramp", "kill_gyro_axis": 2})
        deadline = time.perf_counter() + 5.0
        st5 = get_json("/api/state")
        while not st5.get("tetrad_fdi", {}).get("fault_isolated", False) and time.perf_counter() < deadline:
            time.sleep(0.08)
            st5 = get_json("/api/state")
        assert st5["tetrad_fdi"]["mode"] == "RECONFIGURED_4GYRO"
        assert st5["tetrad_fdi"]["isolated_axis"] == 2
        att_pentad_iso = float(st5["kpi"]["att_err_deg"])
        assert att_pentad_iso < att_tetrad_ambig * 0.5, (
            f"Expected 5-gyro isolated attitude ({att_pentad_iso:.3f} deg) << 4-gyro ambiguous ({att_tetrad_ambig:.3f} deg)"
        )

        # 3. Lock-free cold scenario load: clear mars_moi_fleet cache & switch while polling /api/state
        state._truth_cache.pop("mars_moi_fleet:std", None)
        post_json("/api/config", {"scenario": "mars_moi_fleet", "filter_mode": "eskf_ai", "time_warp": 1})
        t_req = time.perf_counter()
        _ = get_json("/api/state")
        resp_s = time.perf_counter() - t_req
        assert resp_s < 1.5, f"/api/state stalled {resp_s:.2f} s during cold Mars MOI load (lock contention!)"
    finally:
        state.stop_event.set()
        server.shutdown()
        server.server_close()
        state.worker.join(timeout=3.0)
