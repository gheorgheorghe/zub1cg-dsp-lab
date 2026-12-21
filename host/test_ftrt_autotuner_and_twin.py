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
    res = run_ensemble_digital_twin(mock=True, seeds_per_branch=2, epochs_s=epochs)
    assert len(res["epochs"]) == 2
    assert res["aggregate"]["total_rollouts_executed"] == 16

    for ep in res["epochs"]:
        by_key = {b["key"]: b for b in ep["branches"]}
        nom = by_key["nominal_recovery"]
        gnss_loss = by_key["total_gnss_loss_radalt_only"]

        assert nom["cep95_m"] < LZ1_PAD_SAFE_RADIUS_M
        assert nom["gate_verdict"] == "COMMIT_TO_PAD"

        # Total GNSS failure: vertical RadAlt keeps altitude error small, while horizontal drift triggers DIVERT!
        assert gnss_loss["mean_td_alt_err_m"] < 3.0
        assert gnss_loss["cep95_m"] > LZ1_PAD_SAFE_RADIUS_M
        assert gnss_loss["gate_verdict"] == "DIVERT_OFFSHORE"
