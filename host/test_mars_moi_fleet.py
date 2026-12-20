#!/usr/bin/env python3
"""Unit and physics-falsification test suite for Earth->Mars Transfer & 8-Satellite Fleet MOI."""

from __future__ import annotations

import math

import numpy as np
import pytest

from host.mars_moi_fleet import (
    G0_M_S2,
    MOI_V_INF_NOM_M_S,
    R_MARS_M,
    SC_ISP_S,
    SC_WET_MASS_KG,
    bplane_radius_for_periapsis,
    build_mars_moi_cockpit_truth,
    periapsis_from_bplane,
    run_mars_fleet_monte_carlo,
    run_moi_burn_6dof,
    solve_earth_mars_transfer,
    state_to_orbital_elements,
)


def test_heliocentric_earth_mars_transfer_physics() -> None:
    tr = solve_earth_mars_transfer(tof_days=212.0)
    assert tr["tof_days"] == pytest.approx(212.0, abs=0.1)
    assert 6.0 <= tr["c3_km2_s2"] <= 22.0
    assert 1.8 <= tr["v_inf_arr_km_s"] <= 5.0
    assert 4.0 <= tr["light_time_min"] <= 24.0
    assert len(tr["sc_au"]) == 180
    assert len(tr["tcm_pts_au"]) == 3
    r_dep = math.hypot(tr["sc_au"][0][0], tr["sc_au"][0][1])
    r_arr = math.sqrt(sum(c * c for c in tr["sc_au"][-1]))
    assert r_dep == pytest.approx(1.0, abs=0.01)
    assert 1.38 <= r_arr <= 1.65


def test_bplane_periapsis_roundtrip_and_zero_thrust_energy_conservation() -> None:
    rp_in = R_MARS_M + 320_000.0
    b_m = bplane_radius_for_periapsis(rp_in, MOI_V_INF_NOM_M_S)
    rp_out = periapsis_from_bplane(b_m, MOI_V_INF_NOM_M_S)
    assert rp_out == pytest.approx(rp_in, rel=1e-10)

    coast = run_moi_burn_6dof(
        regime="selfcal_tetrad_fdi",
        sat_id=0,
        seed=7,
        dt=0.5,
        thrust_n=0.0,
        include_j2=False,
        inject_fault_axis=-1,
    )
    e0 = state_to_orbital_elements(coast.pos_m[0], coast.vel_mps[0])
    ef = state_to_orbital_elements(coast.pos_m[-1], coast.vel_mps[-1])
    rel_err = abs(ef["energy_km2_s2"] - e0["energy_km2_s2"]) / abs(e0["energy_km2_s2"])
    assert rel_err < 1e-6
    assert coast.outcome == "ESCAPED"
    assert abs(ef["hp_km"] - 320.0) < 0.05


def test_tsiolkovsky_parity_and_pointing_misalignment_breaks_capture() -> None:
    nom = run_moi_burn_6dof(regime="selfcal_tetrad_fdi", sat_id=0, seed=0, dt=0.5, inject_fault_axis=-1)
    assert nom.captured is True
    assert nom.outcome == "CAPTURED"
    assert 0.15 < nom.e_final < 0.85

    dv_tsio = SC_ISP_S * G0_M_S2 * math.log(SC_WET_MASS_KG / float(nom.mass_hist_kg[-1]))
    assert abs(nom.dv_applied_mps - dv_tsio) / dv_tsio < 1e-3

    mis = run_moi_burn_6dof(
        regime="selfcal_tetrad_fdi",
        sat_id=0,
        seed=0,
        dt=0.5,
        forced_misalign_deg=48.0,
        inject_fault_axis=-1,
    )
    assert mis.captured is False
    assert mis.e_final > nom.e_final + 0.25
    assert mis.dv_loss_pointing_mps > 350.0


def test_midburn_hard_gyro_fault_fdi_on_vs_off() -> None:
    fdi_on = run_moi_burn_6dof(
        regime="selfcal_tetrad_fdi",
        sat_id=1,
        seed=1,
        dt=0.5,
        enable_fdi=True,
        inject_fault_axis=2,
    )
    fdi_off = run_moi_burn_6dof(
        regime="selfcal_tetrad_fdi",
        sat_id=1,
        seed=1,
        dt=0.5,
        enable_fdi=False,
        inject_fault_axis=2,
    )
    assert fdi_on.captured is True
    assert fdi_on.fdi_isolated is True
    assert fdi_on.fdi_isolated_axis == 2
    assert 1 <= fdi_on.fdi_steps_to_isolate <= 3
    assert fdi_off.captured is False
    assert fdi_off.outcome in ("ESCAPED", "IMPACT")


def test_fleet_monte_carlo_and_cockpit_truth_builder() -> None:
    mc = run_mars_fleet_monte_carlo(n_sats=8, n_seeds=2, dt=2.0, use_live_hw=False)
    assert mc["falsification"]["energy_conservation_pass"] is True
    assert mc["falsification"]["bplane_periapsis_pass"] is True
    assert mc["falsification"]["tsiolkovsky_dv_pass"] is True
    assert mc["falsification"]["misalignment_breaks_capture_pass"] is True
    assert mc["falsification"]["midburn_fault_fdi_pass"] is True

    assert mc["regimes"]["selfcal_tetrad_fdi"]["capture_rate_pct"] == 100.0
    assert mc["regimes"]["consumer_mems_eclipse"]["capture_rate_pct"] < mc["regimes"]["selfcal_tetrad_fdi"]["capture_rate_pct"]
    assert mc["regimes"]["consumer_mems_star_aided"]["capture_rate_pct"] > mc["regimes"]["consumer_mems_eclipse"]["capture_rate_pct"]

    truth = build_mars_moi_cockpit_truth(duration_s=1200.0, fs_hz=2.0)
    assert truth["name"] == "mars_moi_fleet"
    assert len(truth["fleet_trajs"]) == 8
    assert truth["mars_radius_km"] == pytest.approx(3389.5, abs=0.1)
    assert np.all(truth["gnss_denied_mask"])
    assert np.any(truth["eclipse_mask"])
    assert truth["e_hist"][0] > 1.0 and truth["e_hist"][-1] < 1.0
