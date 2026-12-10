"""Pytest verification suite for Stage 2 Radar Fixed-Point Golden Model (Milestone 2.1).

Verifies:
  1. Hardware-vs-Canonical grid scaling budget (2048x1024 vs 256x64 vs 64x32 on XCZU1CG)
  2. Multi-target peak detection accuracy, R2SDF SQNR, and noiseless SFDR on 64x32 & 256x64
  3. Zero-Doppler stationary clutter isolation (100% power at doppler_bin == 0)
  4. 2D CA-CFAR false-alarm suppression on noise-only CPIs & bit-exact parity with sim reference
  5. Parabolic sub-bin range/Doppler interpolation accuracy (< 0.15 bin RMSE)
  6. Multi-target crossing track custody (>= 95% custody, 0 ID swaps) via GNN + M-of-N Kalman/Alpha-Beta
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.radar_sim_model import (  # noqa: E402
    CANONICAL_GRID,
    SILICON_GRID,
    SIM_GRID,
    RadarEchoConfig,
    RadarPhysics,
    TargetSpec,
    TrackManager,
    ca_cfar_2d_int,
    compute_sfdr_dbc,
    compute_sqnr_db,
    evaluate_track_custody,
    extract_subbin_detections,
    generate_echo_cpi_int16,
    grid_resource_budget,
    noise_amp_for_complex_sigma,
    parabolic_subbin_peak,
    run_rdm_float,
    run_rdm_pipeline_fixed,
)


def test_hardware_vs_canonical_grid_scaling():
    """Verify documented XCZU1CG BRAM scaling ratio across Canonical, Silicon, and Sim grids."""
    phys = RadarPhysics()
    assert math.isclose(phys.r_unamb_m, 4996.540967, rel_tol=1e-5)
    assert math.isclose(phys.v_max_mps, 165.3267, rel_tol=1e-4)

    b_canon = grid_resource_budget(CANONICAL_GRID.n_range, CANONICAL_GRID.m_pulses, phys)
    b_sil = grid_resource_budget(SILICON_GRID.n_range, SILICON_GRID.m_pulses, phys)
    b_sim = grid_resource_budget(SIM_GRID.n_range, SIM_GRID.m_pulses, phys)

    assert math.isclose(b_canon["corner_turn_mb"], 16.0, rel_tol=1e-9)
    assert b_canon["corner_turn_vs_xczu1cg_ratio"] > 32.0
    assert not b_canon["fits_xczu1cg_bram"]

    assert b_sil["fits_xczu1cg_bram"]
    assert b_sil["corner_turn_bram36k_min"] <= 36
    assert b_sim["fits_xczu1cg_bram"]
    assert b_sim["corner_turn_bram36k_min"] <= 4


@pytest.mark.parametrize(
    "n_range,m_pulses,targets_coords",
    [
        (
            64,
            32,
            [(14, 5, 6800), (27, 11, 5600), (41, 21, 5200), (52, 27, 4800)],
        ),
        (
            256,
            64,
            [(36, 9, 6800), (98, 22, 5800), (164, 41, 5200), (218, 55, 4800)],
        ),
    ],
)
def test_multi_target_detection_sqnr_sfdr(n_range, m_pulses, targets_coords):
    """Verify 4 simultaneous targets on 64x32 and 256x64: 0-bin error, SQNR > 50 dB, SFDR > 55 dBc."""
    targets = [
        TargetSpec(range_bin=r, doppler_bin=d, amp_q15=a, name=f"T{i}")
        for i, (r, d, a) in enumerate(targets_coords)
    ]

    # 1) Noiseless SFDR + R2SDF SQNR check
    cfg_clean = RadarEchoConfig(n_range=n_range, m_pulses=m_pulses, noise_amp=0, clutter_amp=0)
    iq_i, iq_q = generate_echo_cpi_int16(cfg_clean, targets)
    assert iq_i.shape == (m_pulses, n_range)
    assert iq_q.shape == (m_pulses, n_range)

    res_clean = run_rdm_pipeline_fixed(iq_i, iq_q, win_range_en=False, win_doppler_en=False)
    ref_c, _ = run_rdm_float(iq_i, iq_q, win_range_en=False, win_doppler_en=False)

    assert res_clean.rdm_power.shape == (n_range, m_pulses)  # Y = Range, X = Doppler
    sqnr_db = compute_sqnr_db(ref_c, res_clean.rdm_complex)
    sfdr_dbc = compute_sfdr_dbc(
        res_clean.rdm_power,
        signal_coords=[(r, d) for r, d, _ in targets_coords],
        guard_r=1,
        guard_d=1,
    )
    assert sqnr_db > 50.0, f"Fixed-point R2SDF SQNR too low: {sqnr_db:.2f} dB"
    assert sfdr_dbc > 55.0, f"Noiseless multi-target SFDR too low: {sfdr_dbc:.2f} dBc"

    # 2) Noisy CPI 2D CA-CFAR exact multi-target detection with zero false alarms
    noise_amp = noise_amp_for_complex_sigma(0.12)
    cfg_noisy = RadarEchoConfig(
        n_range=n_range,
        m_pulses=m_pulses,
        noise_amp=noise_amp,
        clutter_amp=0,
        prng_seed=0x20261202,
    )
    iq_ni, iq_nq = generate_echo_cpi_int16(cfg_noisy, targets)
    res_noisy = run_rdm_pipeline_fixed(
        iq_ni,
        iq_nq,
        win_range_en=False,
        win_doppler_en=False,
        alpha_q8=int(round(14.0 * 256)),
        nms_en=True,
    )
    expected = sorted((r, d) for r, d, _ in targets_coords)
    actual = sorted((d["range_bin"], d["doppler_bin"]) for d in res_noisy.detections)
    assert actual == expected, f"Expected {expected}, got {actual}"

    # Verify positive SNR margin (> 12 dB) on every detected target
    for det in res_noisy.detections:
        snr_db = 10.0 * math.log10(max(det["cut_power"], 1) / max(det["noise_est"], 1))
        assert snr_db > 12.0, f"Weak target SNR: {snr_db:.2f} dB"


def test_zero_doppler_clutter_isolation():
    """Verify stationary clutter concentrates 100% of energy into doppler_bin == 0."""
    cfg = RadarEchoConfig(
        n_range=64,
        m_pulses=32,
        noise_amp=0,
        clutter_amp=6000,
        prng_seed=0xBEEF1234,
    )
    iq_i, iq_q = generate_echo_cpi_int16(cfg, targets=[])
    # All pulses must be bit-for-bit identical in stationary clutter-only mode
    assert np.all(iq_i == iq_i[0:1, :])
    assert np.all(iq_q == iq_q[0:1, :])

    res = run_rdm_pipeline_fixed(iq_i, iq_q, win_range_en=False, win_doppler_en=False)
    assert int(np.sum(res.rdm_power[:, 0])) > 0
    assert int(np.max(res.rdm_power[:, 1:])) == 0


def test_cfar_false_alarm_suppression_and_sim_parity():
    """Verify CA-CFAR false-alarm suppression on AWGN-only CPIs and 0-LSB parity with sim ref."""
    # Noise-only false-alarm rate check across 10 independent 256x64 CPIs (~150k CUTs)
    alpha_q8 = int(round(14.5 * 256))
    total_fa = 0
    total_cuts = 0
    for cpi in range(10):
        cfg = RadarEchoConfig(
            n_range=256,
            m_pulses=64,
            noise_amp=noise_amp_for_complex_sigma(0.18),
            prng_seed=0x1000_0001 + cpi * 7919,
        )
        iq_i, iq_q = generate_echo_cpi_int16(cfg, targets=[])
        res = run_rdm_pipeline_fixed(iq_i, iq_q, alpha_q8=alpha_q8, nms_en=True)
        total_fa += len(res.detections)
        total_cuts += (256 - 8) * 64

    pfa_emp = total_fa / float(total_cuts)
    assert pfa_emp < 2e-4, f"Empirical CFAR false-alarm rate too high: {pfa_emp:.3e}"

    # Verify exact 0-LSB parity with naive scalar reference loop
    rng = np.random.default_rng(12345)
    pow_map = rng.integers(0, 50_000, size=(64, 32), dtype=np.int64)
    pow_map[20, 7] = 5_000_000
    pow_map[42, 0] = 4_000_000  # Doppler wrap-around edge case!
    pow_map[35, 31] = 3_500_000  # Doppler wrap-around edge case!

    dets_vec = ca_cfar_2d_int(pow_map, alpha_q8=3584, g_r=1, g_d=1, t_r=3, t_d=2, nms_en=True)
    # Compare against exact loop formula from sim/test_radar_rdm_cfar.py
    from sim.test_radar_rdm_cfar import python_ca_cfar_2d_int_ref

    dets_scalar = python_ca_cfar_2d_int_ref(
        pow_map, alpha_q8=3584, g_r=1, g_d=1, t_r=3, t_d=2, nms_en=True
    )
    assert dets_vec == dets_scalar


def test_parabolic_subbin_interpolation_accuracy():
    """Verify parabolic sub-bin range/Doppler interpolation RMSE < 0.15 bins across fractional offsets."""
    n_range, m_pulses = 256, 64
    offsets = [-0.42, -0.27, -0.11, 0.0, 0.14, 0.29, 0.43]
    r_errs = []
    d_errs = []

    for idx, off in enumerate(offsets):
        r_true = 80.0 + off
        d_true = (18.0 - off) % m_pulses
        cfg = RadarEchoConfig(
            n_range=n_range,
            m_pulses=m_pulses,
            noise_amp=noise_amp_for_complex_sigma(0.10),
            prng_seed=0x55AA0001 + idx * 101,
        )
        tgt = TargetSpec(range_bin=r_true, doppler_bin=d_true, amp_q15=12000)
        iq_i, iq_q = generate_echo_cpi_int16(cfg, [tgt])

        # Hann window yields smooth Gaussian-like mainlobe ideal for log-parabolic peak fit
        res = run_rdm_pipeline_fixed(
            iq_i,
            iq_q,
            win_range_en=True,
            win_doppler_en=True,
            alpha_q8=int(round(18.0 * 256)),
            nms_en=True,
        )
        assert len(res.detections) == 1, f"Expected 1 detection at off={off}, got {res.detections}"
        det = res.detections[0]
        r_hat, d_hat = parabolic_subbin_peak(
            res.rdm_power, det["range_bin"], det["doppler_bin"], use_log=True
        )
        r_errs.append(r_hat - r_true)
        # Signed circular Doppler bin error
        dd = (d_hat - d_true + m_pulses / 2.0) % m_pulses - m_pulses / 2.0
        d_errs.append(dd)

    r_rmse = float(np.sqrt(np.mean(np.square(r_errs))))
    d_rmse = float(np.sqrt(np.mean(np.square(d_errs))))
    assert r_rmse < 0.15, f"Range sub-bin RMSE too large: {r_rmse:.4f} bins"
    assert d_rmse < 0.15, f"Doppler sub-bin RMSE too large: {d_rmse:.4f} bins"


@pytest.mark.parametrize("filter_mode", ["kalman", "alpha_beta"])
def test_multi_target_crossing_track_custody(filter_mode):
    """Simulate 2 directly crossing targets + 1 third mover through full fixed-point pipeline.

    Target A (inbound) and Target B (outbound) cross at the EXACT same range mid-scenario
    while separated in Doppler. Verifies >= 95% track custody and 0 ID swaps.
    """
    phys = RadarPhysics()
    n_range, m_pulses = 256, 64
    dt_cpi = 0.25  # 4 Hz scan update rate (10 s total dwell)
    n_frames = 40

    # Three movers: A & B start 700 m apart and cross directly at R = 2500 m at frame 20!
    kinematics = [
        {"name": "Inbound-A", "r0": 2850.0, "v": -70.0, "amp": 0.30},
        {"name": "Outbound-B", "r0": 2150.0, "v": +70.0, "amp": 0.28},
        {"name": "MidRange-C", "r0": 4100.0, "v": -35.0, "amp": 0.26},
    ]

    tm = TrackManager(
        m_confirm=3,
        n_confirm=4,
        max_coast=4,
        gate_chi2=20.0,
        sigma_r_m=phys.range_bin_m(n_range) * 0.35,
        sigma_v_mps=phys.vel_bin_mps(m_pulses) * 0.35,
        sigma_a_mps2=4.0,
        filter_mode=filter_mode,
    )

    truth_trajs: list[list[tuple[float, float]]] = [[] for _ in kinematics]
    confirmed_frames: list[list[tuple[int, float, float]]] = []
    noise_amp = noise_amp_for_complex_sigma(0.10)

    for f in range(n_frames):
        t_s = f * dt_cpi
        frame_targets: list[TargetSpec] = []
        for ti, kin in enumerate(kinematics):
            r_m = kin["r0"] + kin["v"] * t_s
            v_mps = kin["v"]
            truth_trajs[ti].append((r_m, v_mps))
            frame_targets.append(
                TargetSpec.from_physical(
                    range_m=r_m,
                    vel_mps=v_mps,
                    amp_norm=kin["amp"],
                    n_range=n_range,
                    m_pulses=m_pulses,
                    physics=phys,
                    name=kin["name"],
                )
            )

        cfg = RadarEchoConfig(
            n_range=n_range,
            m_pulses=m_pulses,
            noise_amp=noise_amp,
            clutter_amp=0,
            prng_seed=0x7700_0001 + f * 3571,
        )
        iq_i, iq_q = generate_echo_cpi_int16(cfg, frame_targets)
        res = run_rdm_pipeline_fixed(
            iq_i,
            iq_q,
            win_range_en=True,
            win_doppler_en=True,
            alpha_q8=int(round(18.0 * 256)),
            nms_en=True,
        )
        dets_phys = extract_subbin_detections(res.rdm_power, res.detections, physics=phys)
        active = tm.step(dets_phys, dt_s=dt_cpi)
        confirmed_frames.append(
            [(t.track_id, float(t.kf.x[0]), float(t.kf.x[1])) for t in active]
        )

    # Sanity check that Target A and Target B genuinely crossed in range
    r_diff_start = truth_trajs[0][0][0] - truth_trajs[1][0][0]
    r_diff_end = truth_trajs[0][-1][0] - truth_trajs[1][-1][0]
    assert r_diff_start > 0 and r_diff_end < 0

    metrics = evaluate_track_custody(
        truth_trajs,
        confirmed_frames,
        range_tol_m=30.0,
        vel_tol_mps=6.0,
        warmup_frames=3,
    )
    assert metrics["custody_ratio"] >= 0.95, f"{filter_mode} custody too low: {metrics}"
    assert metrics["id_swaps"] == 0, f"{filter_mode} had ID swaps at crossing: {metrics}"
    assert metrics["range_rmse_m"] < 8.0, f"{filter_mode} range RMSE too high: {metrics}"
    assert metrics["vel_rmse_mps"] < 2.5, f"{filter_mode} vel RMSE too high: {metrics}"


def test_fast_c99_echo_xorshift_zero_lsb_parity():
    """Verify compiled C99 xorshift32/echo kernel matches pure Python 0-LSB across multi-CPI state."""
    from model.radar_dsp_fixed import has_fast_c_backend

    assert has_fast_c_backend(), "Expected compiled C99 _radar_dsp_fast.so backend"
    cfg = RadarEchoConfig(
        n_range=128,
        m_pulses=32,
        noise_amp=2400,
        noise_shift=1,
        clutter_amp=1600,
        prng_seed=0xDEADBEEF,
    )
    tgts = [
        TargetSpec(range_bin=19, doppler_bin=7, amp_q15=14000, enable=True),
        TargetSpec(range_bin=73, doppler_bin=24, amp_q15=9500, enable=True),
    ]
    st_c = None
    st_py = None
    for _ in range(3):
        ic, qc, st_c = generate_echo_cpi_int16(cfg, tgts, state=st_c, return_state=True, use_c=True)
        ip, qp, st_py = generate_echo_cpi_int16(cfg, tgts, state=st_py, return_state=True, use_c=False)
        assert np.array_equal(ic, ip)
        assert np.array_equal(qc, qp)
        assert st_c.rng == st_py.rng
        assert st_c.pulse_phase == st_py.pulse_phase
