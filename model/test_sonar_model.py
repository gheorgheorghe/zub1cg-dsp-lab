"""Unit tests for Stage 4 kHz underwater sonar & multipath golden model."""

from pathlib import Path
import numpy as np

from model.sonar_multipath_model import (
    make_environments,
    run_active_sonar_comparison,
    run_comms_equalization,
    run_ula_elevation_beamformer,
    simulate_cir_and_scattering,
    solve_eigenrays,
    thorp_absorption_db_per_km,
)


def test_thorp_absorption_monotonic():
    a2 = thorp_absorption_db_per_km(2.0)
    a10 = thorp_absorption_db_per_km(10.0)
    a25 = thorp_absorption_db_per_km(25.0)
    assert 0.05 < a2 < a10 < a25
    assert 0.7 < a10 < 1.5  # ~1.0 dB/km at 10 kHz


def test_eigenrays_surface_phase_inversion_and_delay_spread():
    env = make_environments()["shallow_littoral"]
    rays, fan = solve_eigenrays(env, max_bounces=4)
    assert len(rays) >= 5
    assert len(fan) >= 10
    assert rays[0].excess_delay_ms == 0.0
    assert rays[0].gain_linear > 0.0
    assert max(r.excess_delay_ms for r in rays) > 20.0
    # Single surface bounce must invert sign (pressure-release boundary)
    surf_rays = [r for r in rays if r.n_surface == 1 and r.n_bottom == 0]
    assert surf_rays and surf_rays[0].gain_linear < 0.0


def test_cir_and_delay_doppler_shapes():
    env = make_environments()["shallow_littoral"]
    rays, _ = solve_eigenrays(env, max_bounces=4)
    out = simulate_cir_and_scattering(env, rays, n_slow=64, n_delay=120)
    assert out["cir_db"].shape == (64, 120)
    assert out["dd_db"].shape == (120, 64)
    assert np.all(np.isfinite(out["cir_db"]))
    assert np.all(np.isfinite(out["dd_db"]))


def test_hfm_beats_lfm_under_wideband_doppler():
    env = make_environments()["shallow_littoral"]
    rays, _ = solve_eigenrays(env, max_bounces=4)
    res = run_active_sonar_comparison(env, rays, target_speed_mps=8.0)
    assert res["doppler_loss_advantage_db"] > 3.0


def test_sparse_dfe_recovers_multipath_and_q15_matches_float64():
    env = make_environments()["shallow_littoral"]
    rays, _ = solve_eigenrays(env, max_bounces=4)
    f64 = run_comms_equalization(rays, eb_n0_db=15.0, n_payload=1600, fixed_point=False, seed=42)
    q15 = run_comms_equalization(rays, eb_n0_db=15.0, n_payload=1600, fixed_point=True, seed=42)
    assert f64["ber_uneq"] > 0.10
    assert f64["ber_dfe"] < 0.01
    assert q15["ber_dfe"] < 0.01
    assert abs(q15["evm_dfe_pct"] - f64["evm_dfe_pct"]) < 1.5


def test_ula_mvdr_improves_direct_to_multipath_ratio():
    env = make_environments()["shallow_littoral"]
    rays, _ = solve_eigenrays(env, max_bounces=4)
    ula = run_ula_elevation_beamformer(rays, n_elem=4)
    assert ula["dmr_mvdr_db"] > ula["dmr_das_db"]
    assert ula["dmr_mvdr_db"] > ula["dmr_single_db"] + 2.0
