#!/usr/bin/env python3
"""Offline CI & Physics Invariant Tests for FTRT Silicon Autotuner and Ensemble Digital Twin."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "host"))

from host.ftrt_ensemble_digital_twin import (
    DEFAULT_DECISION_EPOCHS_S,
    LZ1_PAD_SAFE_RADIUS_M,
    run_ensemble_digital_twin,
)
from host.ftrt_silicon_autotuner import (
    CVG_PI_SPECS,
    CVG_UNTUNED_DEFAULT,
    MaternGPUCB,
    RankMuCMAES,
    params_to_unit,
    run_autotuner_campaign,
    unit_to_params,
)
from host.imu_client import IMU_CMD_FLAG_RESET, ImuClient, ImuNavCmd


def test_unit_cube_roundtrip() -> None:
    u = params_to_unit(CVG_UNTUNED_DEFAULT, CVG_PI_SPECS)
    assert u.shape == (len(CVG_PI_SPECS),)
    assert np.all((u >= 0.0) & (u <= 1.0))
    back = unit_to_params(u, CVG_PI_SPECS)
    for k, v in CVG_UNTUNED_DEFAULT.items():
        assert abs(back[k] - v) <= 1e-6 * max(1.0, abs(v))


def test_cma_es_and_gp_ucb_optimizers_converge() -> None:
    target = np.array([0.72, 0.28, 0.61, 0.19], dtype=np.float64)
    rot = np.array(
        [
            [1.0, 0.3, 0.0, 0.0],
            [-0.3, 1.0, 0.2, 0.0],
            [0.0, -0.2, 1.0, 0.25],
            [0.0, 0.0, -0.25, 1.0],
        ],
        dtype=np.float64,
    )

    def quad_loss(u: np.ndarray) -> float:
        d = rot @ (u - target)
        return float(np.sum(np.array([1.0, 4.0, 9.0, 16.0]) * (d * d)))

    u0 = np.array([0.15, 0.85, 0.15, 0.85], dtype=np.float64)
    init_loss = quad_loss(u0)

    cma = RankMuCMAES(dim=4, u0=u0, sigma0=0.25, pop_size=8, seed=42)
    best_cma = init_loss
    for _ in range(10):
        xs = cma.ask()
        ys = np.array([quad_loss(x) for x in xs])
        best_cma = min(best_cma, float(np.min(ys)))
        cma.tell(xs, ys)
    assert best_cma < 0.08 * init_loss

    gp = MaternGPUCB(dim=4, u0=u0, batch_size=4, n_init_batches=2, kappa=1.8, seed=42)
    best_gp = init_loss
    for _ in range(7):
        xs = gp.ask()
        ys = np.array([quad_loss(x) for x in xs])
        best_gp = min(best_gp, float(np.min(ys)))
        gp.tell(xs, ys)
    assert best_gp < 0.12 * init_loss


def test_imu_client_sample_each_batch_mock() -> None:
    client = ImuClient(mock=True)
    cmds = [ImuNavCmd(step_id=100, flags=IMU_CMD_FLAG_RESET)] + [
        ImuNavCmd(step_id=101 + i, flags=0) for i in range(60)
    ]
    sampled = client.batch_imu_steps(cmds, sample_each_batch=True, ring_batch_size=27)
    assert 2 <= len(sampled) <= 4
    assert sampled[-1].last_step_id == cmds[-1].step_id


def test_autotuner_campaign_offline_mock() -> None:
    res = run_autotuner_campaign(
        mock=True,
        mode="both",
        optimizer="auto",
        cvg_evals=15,
        r5f_evals=9,
    )
    assert res["cvg_pi"] is not None
    assert res["r5f_eskf"] is not None

    cvg = res["cvg_pi"]
    assert cvg["best_cost"] < cvg["initial_cost"]
    assert len(cvg["untuned_trace_eval"]["traces"]["t_s"]) == 640
    assert len(cvg["autotuned_trace_eval"]["traces"]["w_ftr_x_dps"]) == 640

    r5f = res["r5f_eskf"]
    assert r5f["best_cost"] <= r5f["initial_cost"]
    assert r5f["heldout_autotuned"]["pos_rmse_3d_m"] < r5f["heldout_untuned"]["pos_rmse_3d_m"]
    assert len(r5f["heldout_autotuned"]["traces"]["t_s"]) > 50


def test_ensemble_digital_twin_offline_mock() -> None:
    epochs = (DEFAULT_DECISION_EPOCHS_S[1], DEFAULT_DECISION_EPOCHS_S[2])
    res = run_ensemble_digital_twin(mock=True, seeds_per_branch=2, epochs_s=epochs, closed_loop_6dof=True)
    assert res["closed_loop_6dof"] is True
    assert res["plant_mode"] == "closed_loop_6dof_r5f"
    assert len(res["epochs"]) == 2
    assert res["aggregate"]["total_rollouts_executed"] == 16

    for ep in res["epochs"]:
        by_key = {b["key"]: b for b in ep["branches"]}
        nom = by_key["nominal_recovery"]
        ext = by_key["extended_blackout_plume"]
        deg = by_key["degraded_radalt_shear"]
        gnss_loss = by_key["total_gnss_loss_radalt_only"]

        assert nom["landed_fraction"] == 1.0
        assert nom["cep95_m"] < 2.5
        assert nom["mean_impact_speed_mps"] < 2.5
        assert nom["gate_verdict"] == "COMMIT_TO_PAD"

        assert ext["landed_fraction"] == 1.0
        assert ext["cep95_m"] < LZ1_PAD_SAFE_RADIUS_M
        assert ext["gate_verdict"] == "COMMIT_TO_PAD"

        # Closed-loop 6-DOF reachability contrast: late T-2.5s GNSS reacquisition leaves insufficient
        # lateral divert authority so physical rocket misses the 25 m LZ-1 pad -> DIVERT_OFFSHORE!
        assert deg["cep95_m"] > LZ1_PAD_SAFE_RADIUS_M
        assert deg["gate_verdict"] == "DIVERT_OFFSHORE"

        # Total GNSS failure: physical 6-DOF vehicle lands at pad elevation (z=0) far off-pad -> DIVERT!
        assert gnss_loss["landed_fraction"] == 1.0
        assert gnss_loss["mean_td_alt_err_m"] < 1.0
        assert gnss_loss["cep95_m"] > LZ1_PAD_SAFE_RADIUS_M
        assert gnss_loss["gate_verdict"] == "DIVERT_OFFSHORE"

    # Severe Wind-Gust Shear + Thrust/Isp Dispersion physics sensitivity test on C99 6-DOF plant:
    res_disp = run_ensemble_digital_twin(
        mock=True,
        seeds_per_branch=3,
        epochs_s=(DEFAULT_DECISION_EPOCHS_S[1],),
        closed_loop_6dof=True,
        wind_gust_shear_mps=32.0,
        thrust_isp_disp_pct=15.0,
    )
    assert res_disp["wind_gust_shear_mps"] == 32.0
    assert res_disp["thrust_isp_disp_pct"] == 15.0
    ep_d = res_disp["epochs"][0]
    ep_base = res["epochs"][0]
    nom_d = next(b for b in ep_d["branches"] if b["key"] == "nominal_recovery")
    nom_base = next(b for b in ep_base["branches"] if b["key"] == "nominal_recovery")
    ext_d = next(b for b in ep_d["branches"] if b["key"] == "extended_blackout_plume")
    ext_base = next(b for b in ep_base["branches"] if b["key"] == "extended_blackout_plume")
    # Wind shear + engine thrust/Isp dispersion must physically perturb touchdown scatter / impact speed
    assert (nom_d["cep95_m"] > nom_base["cep95_m"]) or (ext_d["cep95_m"] > ext_base["cep95_m"])
    assert any(pt["wind_mps"] > 20.0 and abs(pt["thrust_delta_pct"]) > 1.0 for pt in ep_d["touchdown_scatter"])


def test_wind_thrust_envelope_sweep_mock() -> None:
    from host.ftrt_ensemble_digital_twin import run_wind_thrust_envelope_sweep

    env = run_wind_thrust_envelope_sweep(
        mock=True,
        seeds_per_cell=4,
        wind_grid_mps=(0.0, 12.0, 24.0),
        thrust_isp_grid_pct=(0.0, 18.0),
    )
    assert env["plant_mode"] == "closed_loop_6dof_r5f"
    assert env["aggregate"]["grid_cells"] == 6
    assert env["aggregate"]["total_rollouts_executed"] == 48
    nom = env["branches"]["nominal_recovery"]
    ext = env["branches"]["extended_blackout_plume"]
    assert nom["commit_grid"][0][0] == 1
    assert nom["commit_grid"][1][2] == 0
    assert ext["commit_grid"][1][2] == 0
    assert ext["commit_cells"] <= nom["commit_cells"]
    for br in (nom, ext):
        for iy in range(2):
            for ix in range(3):
                assert br["divert_cause"][iy][ix] in ("go", "pad_cep95", "speed_p95", "tail_seed_pad", "prop_or_unlanded")
                if br["commit_grid"][iy][ix] == 1:
                    assert br["effective_miss_m"][iy][ix] <= 25.0
                    assert br["divert_cause"][iy][ix] == "go"
                else:
                    assert br["effective_miss_m"][iy][ix] > 25.0

    # Also verify Epoch-3 (t = 252.0 s, 2.3 km hover-slam gate) 2D envelope sweep
    env_ep3 = run_wind_thrust_envelope_sweep(
        mock=True,
        seeds_per_cell=4,
        t_epoch_s=252.0,
        wind_grid_mps=(0.0, 24.0),
        thrust_isp_grid_pct=(0.0, 18.0),
    )
    assert env_ep3["t_epoch_s"] == 252.0
    assert 2100.0 <= env_ep3["alt_epoch_m"] <= 2450.0
    assert env_ep3["branches"]["nominal_recovery"]["commit_grid"][0][0] == 1


def test_hootl_cockpit_ftrt_endpoints_mock() -> None:
    import json
    import time
    import urllib.request
    from http.server import ThreadingHTTPServer

    from host.imu_live_web import make_handler, parse_args
    from host.hootl.state import LiveIMUServerState

    args = parse_args(["--mock", "--no-browser", "--scenario", "booster_rtls"])
    state = LiveIMUServerState(args)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    import threading

    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/ftrt_status", timeout=3.0) as resp:
            st0 = json.loads(resp.read().decode("utf-8"))
        assert st0["ok"] is True
        assert "envelope" in st0
        assert st0["envelope"]["ep2"] is not None
        assert st0["envelope"]["ep3"] is not None

        # Trigger fast mock PL CVG autotune via POST /api/ftrt_action
        req = urllib.request.Request(
            f"{base}/api/ftrt_action",
            data=json.dumps({"action": "autotune_cvg", "cvg_evals": 10}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            ack = json.loads(resp.read().decode("utf-8"))
        assert ack["ok"] is True

        deadline = time.monotonic() + 15.0
        done_st = None
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base}/api/ftrt_status", timeout=3.0) as resp:
                cur = json.loads(resp.read().decode("utf-8"))
            if cur["status"] == "done" and not cur["active"]:
                done_st = cur
                break
            time.sleep(0.1)
        assert done_st is not None, "Timed out waiting for autotune_cvg completion"
        assert done_st["autotune"]["cvg_pi"]["best_cost"] < done_st["autotune"]["cvg_pi"]["initial_cost"]

        # Trigger fast mock 6-DOF What-If Fan on Epoch 3 (252 s, 1 seed/branch = 4 rollouts)
        req2 = urllib.request.Request(
            f"{base}/api/ftrt_action",
            data=json.dumps(
                {"action": "whatif_6dof_fan", "epoch": "252", "seeds_per_branch": 1, "closed_loop_6dof": True}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=3.0) as resp:
            ack2 = json.loads(resp.read().decode("utf-8"))
        assert ack2["ok"] is True

        deadline = time.monotonic() + 25.0
        done_wi = None
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base}/api/ftrt_status", timeout=3.0) as resp:
                cur = json.loads(resp.read().decode("utf-8"))
            if cur["status"] == "done" and not cur["active"] and cur["job"] == "whatif_6dof_fan":
                done_wi = cur
                break
            time.sleep(0.1)
        assert done_wi is not None, "Timed out waiting for whatif_6dof_fan completion"
        assert done_wi["whatif"]["closed_loop_6dof"] is True
        assert done_wi["whatif"]["aggregate"]["total_rollouts_executed"] == 4

        # Verify continuous Flight Deck 6-DOF playback accepts live wind-gust shear & thrust/Isp perturbations
        cfg_req = urllib.request.Request(
            f"{base}/api/config",
            data=json.dumps(
                {
                    "scenario": "booster_rtls",
                    "gnc_closed_loop": True,
                    "time_warp": 30,
                    "gnc_wind_mps": 24.0,
                    "gnc_wind_az_deg": 135.0,
                    "gnc_thrust_pct": -8.0,
                    "gnc_isp_pct": -8.0,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(cfg_req, timeout=3.0) as resp:
            cfg_ack = json.loads(resp.read().decode("utf-8"))
        assert cfg_ack["ok"] is True
        assert cfg_ack["cfg"]["gnc_wind_mps"] == 24.0
        assert cfg_ack["cfg"]["gnc_wind_az_deg"] == 135.0
        assert cfg_ack["cfg"]["gnc_thrust_pct"] == -8.0

        seek_req = urllib.request.Request(
            f"{base}/api/config",
            data=json.dumps({"action": "seek", "target_t_s": 245.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(seek_req, timeout=3.0) as resp:
            _ = json.loads(resp.read().decode("utf-8"))

        time.sleep(0.35)
        with urllib.request.urlopen(f"{base}/api/state", timeout=3.0) as resp:
            live_st = json.loads(resp.read().decode("utf-8"))
        assert live_st["gnc"] is not None
        assert live_st["gnc"]["wind_gust_mps"] == 24.0
        assert live_st["gnc"]["wind_now_mps"] > 5.0
        assert live_st["gnc"]["thrust_delta_pct"] == -8.0
        assert live_st["pov_state"]["wind_mps"] > 5.0
        assert len(live_st["pov_state"]["wind_vec_w"]) == 3
    finally:
        state.stop_event.set()
        srv.shutdown()
        srv.server_close()

