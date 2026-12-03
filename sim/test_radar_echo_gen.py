"""cocotb + Verilator verification suite for sv_radar_echo_gen (Milestone 2.2).

Tests:
  1. Standalone sv_radar_echo_gen (N_RANGE=64, M_PULSES=32, N_TARGETS=4):
     - Full-rate II=1 streaming (tready=1): exact N_RANGE*M_PULSES sample count,
       exact tlast pulse cadence, zero bubbles, 0-LSB bit-exact match vs
       model/radar_sim_model.py, 4 simultaneous targets at exact (range, doppler)
       bins with SFDR > 50 dBc.
     - Randomized backpressure (45% tready stalls) + continuous 2-CPI mode with
       4 targets + CLT AWGN + zero-Doppler clutter: AXI4-Stream hold-stability
       check, zero drops/duplicates, 0-LSB bit-exact match across both CPIs.
     - AWGN noise-floor variance check (noise_amp + noise_shift attenuation) and
       zero-Doppler clutter isolation (100% energy in doppler_bin == 0).
  2. End-to-End sv_radar_echo_gen -> sv_radar_rdm_cfar_top direct AXI4-Stream
     wiring smoke test:
     - 4 simultaneous moving targets + AWGN streamed live from sv_radar_echo_gen
       into sv_radar_rdm_cfar_top with zero glue logic.
     - Verifies 0-LSB bit-exact RDM complex & power match vs Python fixed-point
       golden model (run_rdm_pipeline_fixed) and exact 4/4 CA-CFAR detections
       with zero false alarms!
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys

import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

try:
    from cocotb_tools.runner import get_runner
except ImportError:
    from cocotb.runner import get_runner

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.radar_sim_model import (  # noqa: E402
    RadarEchoConfig,
    RadarPhysics,
    TargetSpec,
    compute_sfdr_dbc,
    generate_echo_cpi_int16,
    init_echo_state,
    noise_amp_for_complex_sigma,
    run_rdm_pipeline_fixed,
)


def to_s16(val: int) -> int:
    val &= 0xFFFF
    return val - 0x10000 if (val & 0x8000) else val


def unpack_iq(tdata: int) -> tuple[int, int]:
    return to_s16(tdata & 0xFFFF), to_s16((tdata >> 16) & 0xFFFF)


def pack_vec(vals: list[int], width: int) -> int:
    out = 0
    mask = (1 << width) - 1
    for t, v in enumerate(vals):
        out |= (int(v) & mask) << (t * width)
    return out


def drive_echo_config(dut, cfg: RadarEchoConfig, targets: list[TargetSpec]) -> None:
    """Drive sv_radar_echo_gen packed target/noise/clutter inputs from Python config."""
    en_mask = 0
    phase_r_list = [0] * cfg.n_targets
    phase_d_list = [0] * cfg.n_targets
    amp_list = [0] * cfg.n_targets

    for t_idx, tgt in enumerate(targets[: cfg.n_targets]):
        if tgt.enable:
            en_mask |= 1 << t_idx
        phase_r_list[t_idx] = RadarPhysics.bin_to_phase_inc_u32(tgt.range_bin, cfg.n_range)
        phase_d_list[t_idx] = RadarPhysics.bin_to_phase_inc_u32(tgt.doppler_bin, cfg.m_pulses)
        amp_list[t_idx] = int(tgt.amp_q15) & 0xFFFF

    dut.tgt_enable.value = en_mask
    dut.tgt_phase_r.value = pack_vec(phase_r_list, 32)
    dut.tgt_phase_d.value = pack_vec(phase_d_list, 32)
    dut.tgt_amp.value = pack_vec(amp_list, 16)
    dut.noise_amp.value = int(cfg.noise_amp) & 0xFFFF
    dut.noise_shift.value = int(cfg.noise_shift) & 0xF
    dut.clutter_amp.value = int(cfg.clutter_amp) & 0xFFFF
    dut.prng_seed.value = int(cfg.prng_seed) & 0xFFFFFFFF


async def capture_samples_axis(
    dut,
    n_samples: int,
    n_range: int,
    stall_prob: float = 0.0,
    rng_seed: int = 42,
    check_zero_bubble: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Capture ``n_samples`` AXI4-Stream beats, checking tlast cadence & stall stability."""
    rng = random.Random(rng_seed)
    out_i = np.zeros(n_samples, dtype=np.int16)
    out_q = np.zeros(n_samples, dtype=np.int16)

    got = 0
    cycles = 0
    streaming_started = False
    bubbles = 0

    prev_stalled = False
    prev_tdata = 0
    prev_tlast = 0

    max_cycles = n_samples * 10 + 500
    while got < n_samples:
        rdy = 0 if (stall_prob > 0.0 and rng.random() < stall_prob) else 1
        dut.m_axis_tready.value = rdy
        await RisingEdge(dut.clk)
        cycles += 1
        assert cycles < max_cycles, f"Timed out capturing sample {got}/{n_samples}"

        vld = int(dut.m_axis_tvalid.value)
        tdata = int(dut.m_axis_tdata.value)
        tlast = int(dut.m_axis_tlast.value)

        # Verify AXI4-Stream stability across backpressure stalls
        if prev_stalled:
            assert vld == 1, "AXI4-Stream violation: tvalid dropped while stalled!"
            assert tdata == prev_tdata, "AXI4-Stream violation: tdata changed while stalled!"
            assert tlast == prev_tlast, "AXI4-Stream violation: tlast changed while stalled!"

        if vld:
            streaming_started = True
            if rdy:
                ii, qq = unpack_iq(tdata)
                expected_last = 1 if (got % n_range) == (n_range - 1) else 0
                assert (
                    tlast == expected_last
                ), f"Bad tlast at sample {got}: got {tlast}, expected {expected_last}"
                out_i[got] = ii
                out_q[got] = qq
                got += 1
                prev_stalled = False
            else:
                prev_stalled = True
                prev_tdata = tdata
                prev_tlast = tlast
        else:
            if streaming_started:
                bubbles += 1
            prev_stalled = False

    dut.m_axis_tready.value = 1
    if check_zero_bubble:
        assert bubbles == 0, f"Expected II=1 zero-bubble stream, observed {bubbles} bubbles!"
    return out_i, out_q, cycles


# =============================================================================
# Cocotb Test 1: sv_radar_echo_gen Standalone Bit-Exact, SFDR, Backpressure & Noise
# =============================================================================
@cocotb.test()
async def tb_echo_gen_standalone(dut):
    """Verify 4-target synthesis, II=1 cadence, backpressure, AWGN variance, and clutter."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())  # 100 MHz

    n_range = 64
    m_pulses = 32
    total_samples = n_range * m_pulses

    # Reset
    dut.rst_n.value = 0
    dut.start_cpi.value = 0
    dut.continuous.value = 0
    dut.prng_reseed.value = 0
    dut.prng_seed.value = 0
    dut.tgt_enable.value = 0
    dut.tgt_phase_r.value = 0
    dut.tgt_phase_d.value = 0
    dut.tgt_amp.value = 0
    dut.noise_amp.value = 0
    dut.noise_shift.value = 0
    dut.clutter_amp.value = 0
    dut.m_axis_tready.value = 1
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # -------------------------------------------------------------------------
    # 1a) 4 simultaneous moving targets, noiseless, full-rate II=1 (tready=1)
    # -------------------------------------------------------------------------
    targets_4 = [
        TargetSpec(range_bin=14, doppler_bin=5, amp_q15=6800, name="T0"),
        TargetSpec(range_bin=27, doppler_bin=11, amp_q15=5600, name="T1"),
        TargetSpec(range_bin=41, doppler_bin=21, amp_q15=5200, name="T2"),
        TargetSpec(range_bin=52, doppler_bin=27, amp_q15=4800, name="T3"),
    ]
    cfg_clean = RadarEchoConfig(
        n_range=n_range, m_pulses=m_pulses, n_targets=4, noise_amp=0, clutter_amp=0
    )
    drive_echo_config(dut, cfg_clean, targets_4)

    dut.start_cpi.value = 1
    await RisingEdge(dut.clk)
    dut.start_cpi.value = 0

    rtl_i, rtl_q, cyc_full = await capture_samples_axis(
        dut, total_samples, n_range, stall_prob=0.0, check_zero_bubble=True
    )
    await RisingEdge(dut.clk)
    assert int(dut.cpi_count.value) == 1, f"Expected cpi_count=1, got {int(dut.cpi_count.value)}"
    assert int(dut.m_axis_tvalid.value) == 0, "Expected tvalid=0 after single-shot CPI"

    rtl_i_2d = rtl_i.reshape(m_pulses, n_range)
    rtl_q_2d = rtl_q.reshape(m_pulses, n_range)
    ref_i_2d, ref_q_2d = generate_echo_cpi_int16(cfg_clean, targets_4)

    max_err_i = int(np.max(np.abs(rtl_i_2d.astype(np.int64) - ref_i_2d.astype(np.int64))))
    max_err_q = int(np.max(np.abs(rtl_q_2d.astype(np.int64) - ref_q_2d.astype(np.int64))))
    assert max_err_i == 0 and max_err_q == 0, f"Bit-exact mismatch: err_i={max_err_i}, err_q={max_err_q}"

    # Verify exact 4 target peaks in 2D FFT & SFDR > 50 dBc
    rdm_c = (np.fft.fft2(rtl_i_2d.astype(np.float64) + 1j * rtl_q_2d.astype(np.float64)) / total_samples).T
    rdm_pow = np.abs(rdm_c) ** 2
    flat_top4 = np.argsort(rdm_pow.ravel())[-4:]
    top4_coords = sorted((int(idx // m_pulses), int(idx % m_pulses)) for idx in flat_top4)
    exp_coords = sorted((int(t.range_bin), int(t.doppler_bin)) for t in targets_4)
    sfdr_dbc = compute_sfdr_dbc(rdm_pow, signal_coords=exp_coords, guard_r=1, guard_d=1)
    cocotb.log.info(
        f"[EchoGen 4-Target Noiseless] top4={top4_coords} (exp {exp_coords}), "
        f"SFDR={sfdr_dbc:.2f} dBc, cycles={cyc_full}, max_err=(0,0) LSB"
    )
    assert top4_coords == exp_coords
    assert sfdr_dbc > 50.0, f"Noiseless SFDR too low: {sfdr_dbc:.2f} dBc"

    # -------------------------------------------------------------------------
    # 1b) Continuous 2-CPI + 45% random backpressure + AWGN + Clutter (0-LSB!)
    # -------------------------------------------------------------------------
    cfg_full = RadarEchoConfig(
        n_range=n_range,
        m_pulses=m_pulses,
        n_targets=4,
        noise_amp=noise_amp_for_complex_sigma(0.12),
        noise_shift=0,
        clutter_amp=2500,
        prng_seed=0x20261202,
    )
    drive_echo_config(dut, cfg_full, targets_4)
    dut.prng_reseed.value = 1
    dut.continuous.value = 1
    await RisingEdge(dut.clk)
    dut.prng_reseed.value = 0

    # Capture 2 full back-to-back CPIs under 45% random tready stalls
    rtl_2cpi_i, rtl_2cpi_q, cyc_bp = await capture_samples_axis(
        dut, 2 * total_samples, n_range, stall_prob=0.45, rng_seed=1337
    )
    dut.continuous.value = 0
    # Drain any remaining sample from CPI 3 that may have launched on the boundary
    await RisingEdge(dut.clk)

    st = init_echo_state(n_targets=4, prng_seed=cfg_full.prng_seed)
    ref0_i, ref0_q, st = generate_echo_cpi_int16(cfg_full, targets_4, state=st, return_state=True)
    ref1_i, ref1_q, st = generate_echo_cpi_int16(cfg_full, targets_4, state=st, return_state=True)
    ref_2cpi_i = np.concatenate([ref0_i.ravel(), ref1_i.ravel()])
    ref_2cpi_q = np.concatenate([ref0_q.ravel(), ref1_q.ravel()])

    err_bp_i = int(np.max(np.abs(rtl_2cpi_i.astype(np.int64) - ref_2cpi_i.astype(np.int64))))
    err_bp_q = int(np.max(np.abs(rtl_2cpi_q.astype(np.int64) - ref_2cpi_q.astype(np.int64))))
    cocotb.log.info(
        f"[EchoGen 2-CPI Continuous + 45% Backpressure] cycles={cyc_bp}, "
        f"max_err=({err_bp_i},{err_bp_q}) LSB"
    )
    assert err_bp_i == 0 and err_bp_q == 0, f"Backpressure bit-exact mismatch: ({err_bp_i}, {err_bp_q})"

    # Reset cleanly before noise-floor & clutter-isolation checks
    dut.rst_n.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # -------------------------------------------------------------------------
    # 1c) AWGN noise floor variance + noise_shift scaling verification
    # -------------------------------------------------------------------------
    variances = []
    for shf in (0, 2):
        cfg_n = RadarEchoConfig(
            n_range=n_range,
            m_pulses=m_pulses,
            n_targets=4,
            noise_amp=5600,
            noise_shift=shf,
            clutter_amp=0,
            prng_seed=0x55AA1234,
        )
        drive_echo_config(dut, cfg_n, [])
        dut.prng_reseed.value = 1
        dut.start_cpi.value = 1
        await RisingEdge(dut.clk)
        dut.prng_reseed.value = 0
        dut.start_cpi.value = 0

        ni, nq, _ = await capture_samples_axis(dut, total_samples, n_range, stall_prob=0.0)
        await RisingEdge(dut.clk)
        emp_var = float(np.mean(ni.astype(np.float64) ** 2 + nq.astype(np.float64) ** 2))
        theo_var = (2.0 / 3.0) * (float(cfg_n.noise_amp) / float(1 << shf)) ** 2
        rel_err = abs(emp_var - theo_var) / theo_var
        cocotb.log.info(
            f"[EchoGen AWGN noise_shift={shf}] emp_var={emp_var:.1f}, theo_var={theo_var:.1f} "
            f"(rel_err={rel_err*100:.2f}%)"
        )
        assert rel_err < 0.12, f"AWGN variance mismatch at shift={shf}: {emp_var} vs {theo_var}"
        variances.append(emp_var)

    atten_db = 10.0 * math.log10(variances[0] / variances[1])
    assert 11.0 < atten_db < 13.0, f"Expected ~12 dB attenuation for noise_shift=2, got {atten_db:.2f} dB"

    # -------------------------------------------------------------------------
    # 1d) Zero-Doppler stationary clutter isolation
    # -------------------------------------------------------------------------
    cfg_clut = RadarEchoConfig(
        n_range=n_range,
        m_pulses=m_pulses,
        n_targets=4,
        noise_amp=0,
        clutter_amp=4500,
        prng_seed=0xCAFE0001,
    )
    drive_echo_config(dut, cfg_clut, [])
    dut.start_cpi.value = 1
    await RisingEdge(dut.clk)
    dut.start_cpi.value = 0

    ci, cq, _ = await capture_samples_axis(dut, total_samples, n_range, stall_prob=0.0)
    ci_2d = ci.reshape(m_pulses, n_range)
    cq_2d = cq.reshape(m_pulses, n_range)
    clut_rdm = (np.fft.fft2(ci_2d.astype(np.float64) + 1j * cq_2d.astype(np.float64)) / total_samples).T
    clut_pow = np.abs(clut_rdm) ** 2
    assert float(np.sum(clut_pow[:, 0])) > 1e5
    assert float(np.max(clut_pow[:, 1:])) < 1e-6, "Non-zero energy leaked outside doppler_bin=0!"
    cocotb.log.info("[EchoGen Zero-Doppler Clutter] 100.0% power strictly in doppler_bin=0")


# =============================================================================
# Cocotb Test 2: End-to-End sv_radar_echo_gen -> sv_radar_rdm_cfar_top
# =============================================================================
@cocotb.test()
async def tb_echo_to_rdm_cfar_end_to_end(dut):
    """Stream 4 moving targets + AWGN directly from sv_radar_echo_gen into sv_radar_rdm_cfar_top."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())  # 100 MHz

    n_range = 64
    m_pulses = 32
    alpha_q8 = int(round(14.0 * 256))

    # Reset
    dut.rst_n.value = 0
    dut.start_cpi.value = 0
    dut.continuous.value = 0
    dut.prng_reseed.value = 0
    dut.prng_seed.value = 0
    dut.tgt_enable.value = 0
    dut.tgt_phase_r.value = 0
    dut.tgt_phase_d.value = 0
    dut.tgt_amp.value = 0
    dut.noise_amp.value = 0
    dut.noise_shift.value = 0
    dut.clutter_amp.value = 0
    dut.win_range_en.value = 0
    dut.win_doppler_en.value = 0
    dut.cfar_alpha_q8.value = alpha_q8
    dut.cfar_nms_en.value = 1
    for _ in range(6):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    targets_4 = [
        TargetSpec(range_bin=14, doppler_bin=5, amp_q15=7200, name="T0"),
        TargetSpec(range_bin=27, doppler_bin=11, amp_q15=6000, name="T1"),
        TargetSpec(range_bin=41, doppler_bin=21, amp_q15=5600, name="T2"),
        TargetSpec(range_bin=52, doppler_bin=27, amp_q15=5200, name="T3"),
    ]
    cfg = RadarEchoConfig(
        n_range=n_range,
        m_pulses=m_pulses,
        n_targets=4,
        noise_amp=noise_amp_for_complex_sigma(0.11),
        noise_shift=0,
        clutter_amp=0,
        prng_seed=0x2026BEEF,
    )
    drive_echo_config(dut, cfg, targets_4)

    # Trigger single CPI cleanly
    dut.prng_reseed.value = 1
    dut.start_cpi.value = 1
    await RisingEdge(dut.clk)
    dut.prng_reseed.value = 0
    dut.start_cpi.value = 0

    rtl_rdm_i = np.zeros((n_range, m_pulses), dtype=np.int16)
    rtl_rdm_q = np.zeros((n_range, m_pulses), dtype=np.int16)
    rtl_rdm_pow = np.zeros((n_range, m_pulses), dtype=np.int64)
    rtl_rdm_seen = np.zeros((n_range, m_pulses), dtype=bool)
    rtl_dets: list[dict[str, int]] = []

    cpi_done = False
    cycles = 0
    for _ in range(50_000):
        await RisingEdge(dut.clk)
        cycles += 1
        if int(dut.rdm_valid.value):
            rb = int(dut.rdm_range_bin.value)
            db = int(dut.rdm_doppler_bin.value)
            rtl_rdm_i[rb, db] = to_s16(int(dut.rdm_i.value))
            rtl_rdm_q[rb, db] = to_s16(int(dut.rdm_q.value))
            rtl_rdm_pow[rb, db] = int(dut.rdm_power.value)
            rtl_rdm_seen[rb, db] = True
        if int(dut.det_valid.value):
            rtl_dets.append(
                {
                    "range_bin": int(dut.det_range_bin.value),
                    "doppler_bin": int(dut.det_doppler_bin.value),
                    "cut_power": int(dut.det_cut_power.value),
                    "noise_est": int(dut.det_noise_est.value),
                }
            )
        if int(dut.rdm_cpi_done.value):
            cpi_done = True
            break

    assert cpi_done, "Timed out waiting for rdm_cpi_done!"
    await RisingEdge(dut.clk)
    assert np.all(rtl_rdm_seen), f"Missing RDM cells: {int(np.sum(~rtl_rdm_seen))}"
    assert int(dut.echo_cpi_count.value) == 1
    assert int(dut.rdm_cpi_count.value) == 1

    # Compare entire hardware pipeline end-to-end vs Python golden model (0-LSB!)
    iq_i_ref, iq_q_ref = generate_echo_cpi_int16(cfg, targets_4)
    py_res = run_rdm_pipeline_fixed(
        iq_i_ref,
        iq_q_ref,
        win_range_en=False,
        win_doppler_en=False,
        alpha_q8=alpha_q8,
        nms_en=True,
    )

    err_i = int(np.max(np.abs(rtl_rdm_i.astype(np.int64) - py_res.rdm_i.astype(np.int64))))
    err_q = int(np.max(np.abs(rtl_rdm_q.astype(np.int64) - py_res.rdm_q.astype(np.int64))))
    err_p = int(np.max(np.abs(rtl_rdm_pow - py_res.rdm_power)))

    exp_coords = sorted((int(t.range_bin), int(t.doppler_bin)) for t in targets_4)
    got_coords = sorted((d["range_bin"], d["doppler_bin"]) for d in rtl_dets)
    cocotb.log.info(
        f"[End-to-End EchoGen -> RDM+CFAR] cycles={cycles}, dets={got_coords}, "
        f"RDM max_err=(I:{err_i}, Q:{err_q}, Pow:{err_p}) LSB"
    )
    assert err_i == 0 and err_q == 0 and err_p == 0, (
        f"End-to-end RDM mismatch vs Python fixed-point golden model: I={err_i}, Q={err_q}, P={err_p}"
    )
    assert rtl_dets == py_res.detections, f"CFAR mismatch: RTL={rtl_dets} vs PY={py_res.detections}"
    assert got_coords == exp_coords, f"Expected targets {exp_coords}, got {got_coords}"


# =============================================================================
# Pytest Entry Points (Verilator via cocotb.runner)
# =============================================================================
def test_radar_echo_gen_standalone():
    """Run cocotb standalone verification for sv_radar_echo_gen (64x32, 4 targets)."""
    runner = get_runner("verilator")
    runner.build(
        verilog_sources=[REPO_ROOT / "rtl" / "radar_rf" / "sv_radar_echo_gen.sv"],
        hdl_toplevel="sv_radar_echo_gen",
        parameters={"N_RANGE": 64, "M_PULSES": 32, "N_TARGETS": 4},
        build_dir=REPO_ROOT / "sim" / "sim_build" / "radar_echo_gen",
        build_args=["--sv", "-Wall"],
        always=True,
    )
    runner.test(
        hdl_toplevel="sv_radar_echo_gen",
        test_module="test_radar_echo_gen",
        testcase="tb_echo_gen_standalone",
        extra_env={"PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'sim'}"},
    )


def test_echo_gen_to_rdm_cfar_smoke():
    """Run end-to-end cocotb smoke test wiring sv_radar_echo_gen -> sv_radar_rdm_cfar_top."""
    runner = get_runner("verilator")
    runner.build(
        verilog_sources=[
            REPO_ROOT / "rtl" / "radar_rf" / "sv_radar_echo_gen.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "sv_fft_radix2.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "sv_bram_corner_turn.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "sv_ca_cfar_2d.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "sv_radar_rdm_cfar_top.sv",
            REPO_ROOT / "sim" / "tb_echo_to_rdm_cfar.sv",
        ],
        hdl_toplevel="tb_echo_to_rdm_cfar",
        parameters={"N_RANGE": 64, "M_PULSES": 32, "N_TARGETS": 4},
        build_dir=REPO_ROOT / "sim" / "sim_build" / "radar_echo_to_rdm_cfar",
        build_args=["--sv", "-Wall"],
        always=True,
    )
    runner.test(
        hdl_toplevel="tb_echo_to_rdm_cfar",
        test_module="test_radar_echo_gen",
        testcase="tb_echo_to_rdm_cfar_end_to_end",
        extra_env={"PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'sim'}"},
    )
