"""cocotb + Verilator verification suite for Stage 2 Radar AXI4-Lite + AXI4-Stream Wrapper.

Verifies `rtl/radar_rf/radar_rf_axis_wrap.sv` (64x32 fast-sim grid) against
`model/radar_sim_model.py` (0-LSB bit-exact fixed-point golden model):
  1. AXI4-Lite register R/W, reset defaults (`VERSION == 0x5A55_0201`,
     `GRID_INFO == (64<<16)|32`, `SCRATCH`, `CFAR_CFG`, target/noise/seed regs),
     independent AW/W handshakes, and self-clearing W1P bits.
  2. Internal Echo Gen mode (`src_sel=0`, `dma_out_mode=0`): 4 moving targets +
     CLT AWGN configured over AXI-Lite, full 64x32=2048-word RDM capture on
     `m_axis` under 45% randomized `m_axis_tready` backpressure with exact
     `m_axis_tlast` on word 2047 and `m_axis_tkeep == 0xF`, PLUS non-destructive
     peek & explicit pop of all 4 detections from the 64-entry AXI-Lite CFAR
     FIFO mailbox — 0-LSB RDM & 4/4 CFAR bit-exact parity.
  3. External MM2S mode (`src_sel=1`, `dma_out_mode=0`) with Range+Doppler Hann
     windowing enabled (`CTRL[7:6] = 2'b11`): Q1.15 CPI streamed through `s_axis`
     with randomized `tvalid` gaps & `m_axis_tready` backpressure — 0-LSB RDM &
     CFAR mailbox parity against `run_rdm_pipeline_fixed`.
  4. Sparse CFAR DMA mode (`dma_out_mode=1`):
     - 4-target CPI -> exact 8-word (4 x 2-word) sparse detection packet with
       `m_axis_tlast` on word 7, matching both golden model and AXI-Lite mailbox.
     - 0-detection CPI -> exact 2-word sentinel `[0xFFFF_FFFF, 0x0000_0000]`
       with `m_axis_tlast` on word 1 so AXI-DMA S2MM always finishes cleanly.
"""

from __future__ import annotations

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
    generate_echo_cpi_int16,
    noise_amp_for_complex_sigma,
    pack_iq_axis,
    run_rdm_pipeline_fixed,
)


# Register byte offsets (matching rtl/radar_rf/radar_rf_axis_wrap.sv)
REG_CTRL           = 0x00
REG_CFAR_CFG       = 0x04
REG_CFAR_MIN_POW   = 0x08
REG_ECHO_NOISE_CFG = 0x0C
REG_ECHO_CLUT_TGT  = 0x10
REG_TGT0_BASE      = 0x14  # stride = 12 bytes (PHASE_R, PHASE_D, AMP)
REG_ECHO_SEED      = 0x44

REG_STATUS         = 0x80
REG_CPI_COUNT      = 0x84
REG_ECHO_CPI_COUNT = 0x88
REG_GRID_INFO      = 0x8C
REG_DET_FIFO_META  = 0x90
REG_DET_FIFO_POW   = 0x94
REG_DET_FIFO_NOISE = 0x98
REG_DET_FIFO_POP   = 0x9C
REG_SCRATCH        = 0xE8
REG_VERSION        = 0xEC

CTRL_SRC_SEL         = 1 << 0
CTRL_ECHO_CONTINUOUS = 1 << 1
CTRL_ECHO_START_CPI  = 1 << 2
CTRL_DMA_OUT_MODE    = 1 << 3
CTRL_SOFT_RESET      = 1 << 4
CTRL_DET_FIFO_CLEAR  = 1 << 5
CTRL_WIN_RANGE_EN    = 1 << 6
CTRL_WIN_DOPPLER_EN  = 1 << 7
CTRL_MTI_EN          = 1 << 8


async def axil_write(dut, addr: int, data: int, wstrb: int = 0xF, stagger_w: int = 0) -> None:
    """Perform a single AXI4-Lite write (supports optional AW/W skew to test SmartConnect)."""
    dut.s_axi_awaddr.value = addr & 0xFF
    dut.s_axi_wdata.value = data & 0xFFFFFFFF
    dut.s_axi_wstrb.value = wstrb & 0xF
    dut.s_axi_bready.value = 1

    if stagger_w > 0:
        # Assert AW first, wait stagger_w cycles, then assert W
        dut.s_axi_awvalid.value = 1
        dut.s_axi_wvalid.value = 0
        aw_done = False
        for _ in range(stagger_w):
            await RisingEdge(dut.aclk)
            if dut.s_axi_awvalid.value and dut.s_axi_awready.value:
                aw_done = True
                dut.s_axi_awvalid.value = 0
        dut.s_axi_wvalid.value = 1
        w_done = False
    elif stagger_w < 0:
        # Assert W first, wait |stagger_w| cycles, then assert AW
        dut.s_axi_awvalid.value = 0
        dut.s_axi_wvalid.value = 1
        w_done = False
        for _ in range(-stagger_w):
            await RisingEdge(dut.aclk)
            if dut.s_axi_wvalid.value and dut.s_axi_wready.value:
                w_done = True
                dut.s_axi_wvalid.value = 0
        dut.s_axi_awvalid.value = 1
        aw_done = False
    else:
        dut.s_axi_awvalid.value = 1
        dut.s_axi_wvalid.value = 1
        aw_done = False
        w_done = False

    while not (aw_done and w_done):
        await RisingEdge(dut.aclk)
        if dut.s_axi_awvalid.value and dut.s_axi_awready.value:
            aw_done = True
            dut.s_axi_awvalid.value = 0
        if dut.s_axi_wvalid.value and dut.s_axi_wready.value:
            w_done = True
            dut.s_axi_wvalid.value = 0

    while not int(dut.s_axi_bvalid.value):
        await RisingEdge(dut.aclk)
    assert int(dut.s_axi_bresp.value) == 0, f"Non-OKAY BRESP: {int(dut.s_axi_bresp.value)}"
    await RisingEdge(dut.aclk)
    dut.s_axi_bready.value = 0


async def axil_read(dut, addr: int) -> int:
    """Perform a single AXI4-Lite read."""
    dut.s_axi_araddr.value = addr & 0xFF
    dut.s_axi_arvalid.value = 1
    dut.s_axi_rready.value = 1
    while True:
        await RisingEdge(dut.aclk)
        if dut.s_axi_arvalid.value and dut.s_axi_arready.value:
            dut.s_axi_arvalid.value = 0
            break
    while not int(dut.s_axi_rvalid.value):
        await RisingEdge(dut.aclk)
    assert int(dut.s_axi_rresp.value) == 0, f"Non-OKAY RRESP: {int(dut.s_axi_rresp.value)}"
    val = int(dut.s_axi_rdata.value)
    await RisingEdge(dut.aclk)
    dut.s_axi_rready.value = 0
    return val


async def program_echo_targets_axil(
    dut,
    cfg: RadarEchoConfig,
    targets: list[TargetSpec],
) -> None:
    """Program echo generator targets, AWGN, clutter, and PRNG seed over AXI4-Lite."""
    en_mask = 0
    for t_idx in range(4):
        base = REG_TGT0_BASE + t_idx * 12
        if t_idx < len(targets):
            tgt = targets[t_idx]
            if tgt.enable:
                en_mask |= 1 << t_idx
            ph_r = RadarPhysics.bin_to_phase_inc_u32(tgt.range_bin, cfg.n_range)
            ph_d = RadarPhysics.bin_to_phase_inc_u32(tgt.doppler_bin, cfg.m_pulses)
            amp = int(tgt.amp_q15) & 0xFFFF
        else:
            ph_r, ph_d, amp = 0, 0, 0
        await axil_write(dut, base + 0, ph_r)
        await axil_write(dut, base + 4, ph_d)
        await axil_write(dut, base + 8, amp)

    await axil_write(dut, REG_ECHO_NOISE_CFG, ((cfg.noise_shift & 0xF) << 16) | (cfg.noise_amp & 0xFFFF))
    await axil_write(dut, REG_ECHO_CLUT_TGT, ((en_mask & 0xF) << 16) | (cfg.clutter_amp & 0xFFFF))
    await axil_write(dut, REG_ECHO_SEED, cfg.prng_seed & 0xFFFFFFFF)


async def capture_m_axis_frame(
    dut,
    max_words: int,
    stall_prob: float = 0.0,
    rng_seed: int = 123,
    max_cycles: int = 150_000,
) -> tuple[list[int], int]:
    """Capture one `m_axis` packet until `m_axis_tlast == 1` with randomized backpressure.

    Checks strict AXI4-Stream hold-stability across stalls and `m_axis_tkeep == 0xF`.
    """
    rng = random.Random(rng_seed)
    words: list[int] = []
    cycles = 0

    prev_stalled = False
    prev_tdata = 0
    prev_tkeep = 0
    prev_tlast = 0

    while True:
        rdy = 0 if (stall_prob > 0.0 and rng.random() < stall_prob) else 1
        dut.m_axis_tready.value = rdy
        await RisingEdge(dut.aclk)
        cycles += 1
        assert cycles < max_cycles, f"Timed out capturing m_axis frame after {len(words)} words"

        vld = int(dut.m_axis_tvalid.value)
        tdata = int(dut.m_axis_tdata.value)
        tkeep = int(dut.m_axis_tkeep.value)
        tlast = int(dut.m_axis_tlast.value)

        if prev_stalled:
            assert vld == 1, "AXI4-Stream violation: m_axis_tvalid dropped while stalled!"
            assert tdata == prev_tdata, "AXI4-Stream violation: m_axis_tdata changed while stalled!"
            assert tkeep == prev_tkeep, "AXI4-Stream violation: m_axis_tkeep changed while stalled!"
            assert tlast == prev_tlast, "AXI4-Stream violation: m_axis_tlast changed while stalled!"

        if vld:
            assert tkeep == 0xF, f"Expected m_axis_tkeep == 0xF, got 0x{tkeep:X}"
            if rdy:
                words.append(tdata)
                prev_stalled = False
                if tlast:
                    break
                assert len(words) < max_words, (
                    f"Captured {len(words)} words without seeing m_axis_tlast!"
                )
            else:
                prev_stalled = True
                prev_tdata = tdata
                prev_tkeep = tkeep
                prev_tlast = tlast
        else:
            prev_stalled = False

    dut.m_axis_tready.value = 1
    return words, cycles


async def drain_det_fifo_axil(dut, check_non_destructive_peek: bool = False) -> list[dict[str, int]]:
    """Pop all detections currently queued in the 64-entry AXI-Lite CFAR mailbox."""
    dets: list[dict[str, int]] = []
    while True:
        st = await axil_read(dut, REG_STATUS)
        empty = (st >> 2) & 1
        count = (st >> 8) & 0xFF
        if empty:
            assert count == 0, f"STATUS inconsistent: empty=1 but count={count}"
            break

        meta = await axil_read(dut, REG_DET_FIFO_META)
        pow_v = await axil_read(dut, REG_DET_FIFO_POW)
        noise_v = await axil_read(dut, REG_DET_FIFO_NOISE)

        if check_non_destructive_peek and len(dets) == 0:
            # Verify reading META/POW/NOISE again does NOT pop or alter the head
            assert await axil_read(dut, REG_DET_FIFO_META) == meta
            assert await axil_read(dut, REG_DET_FIFO_POW) == pow_v
            assert await axil_read(dut, REG_DET_FIFO_NOISE) == noise_v
            st_again = await axil_read(dut, REG_STATUS)
            assert ((st_again >> 8) & 0xFF) == count, "Peek accidentally popped detection FIFO!"

        # Explicit W1P pop
        await axil_write(dut, REG_DET_FIFO_POP, 1)

        dets.append(
            {
                "cpi_id": (meta >> 24) & 0xFF,
                "doppler_bin": (meta >> 12) & 0xFFF,
                "range_bin": meta & 0xFFF,
                "cut_power": pow_v,
                "noise_est": noise_v,
            }
        )
    return dets


async def wait_for_cpi_count(dut, target_cpi: int, max_polls: int = 5000) -> int:
    """Poll CPI_COUNT over AXI-Lite until it reaches target_cpi."""
    for _ in range(max_polls):
        cnt = await axil_read(dut, REG_CPI_COUNT)
        if cnt >= target_cpi:
            return cnt
        for _ in range(10):
            await RisingEdge(dut.aclk)
    raise AssertionError(f"Timed out waiting for CPI_COUNT >= {target_cpi}")


@cocotb.test()
async def tb_stage2_radar_axis_full_suite(dut):
    """Comprehensive AXI4-Lite + AXI4-Stream verification of radar_rf_axis_wrap (64x32)."""
    cocotb.start_soon(Clock(dut.aclk, 10, units="ns").start())  # 100 MHz

    n_range = 64
    m_pulses = 32
    total_cells = n_range * m_pulses

    # Reset
    dut.aresetn.value = 0
    dut.s_axi_awaddr.value = 0
    dut.s_axi_awvalid.value = 0
    dut.s_axi_wdata.value = 0
    dut.s_axi_wstrb.value = 0
    dut.s_axi_wvalid.value = 0
    dut.s_axi_bready.value = 0
    dut.s_axi_araddr.value = 0
    dut.s_axi_arvalid.value = 0
    dut.s_axi_rready.value = 0
    dut.s_axis_tdata.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.m_axis_tready.value = 1

    for _ in range(6):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    await RisingEdge(dut.aclk)

    # =========================================================================
    # TEST 1: AXI4-Lite Register R/W, Reset Defaults, Skewed AW/W & W1P Bits
    # =========================================================================
    ver = await axil_read(dut, REG_VERSION)
    grid = await axil_read(dut, REG_GRID_INFO)
    cfar_cfg_def = await axil_read(dut, REG_CFAR_CFG)
    cfar_min_def = await axil_read(dut, REG_CFAR_MIN_POW)
    seed_def = await axil_read(dut, REG_ECHO_SEED)
    st_init = await axil_read(dut, REG_STATUS)
    unmapped = await axil_read(dut, 0xFC)

    assert ver == 0x5A550201, f"Unexpected VERSION: 0x{ver:08X}"
    assert grid == ((n_range << 16) | m_pulses), f"Unexpected GRID_INFO: 0x{grid:08X}"
    assert cfar_cfg_def == 0x00000C00, f"Unexpected default CFAR_CFG: 0x{cfar_cfg_def:08X}"
    assert cfar_min_def == 0x00000100, f"Unexpected default CFAR_MIN_POW: 0x{cfar_min_def:08X}"
    assert seed_def == 0xACE1BEEF, f"Unexpected default ECHO_SEED: 0x{seed_def:08X}"
    assert (st_init & 0xFFFF) == 0x0004, f"Expected STATUS empty=1 only, got 0x{st_init:08X}"
    assert unmapped == 0xDEADBEEF, f"Expected 0xDEADBEEF for unmapped reg, got 0x{unmapped:08X}"

    # Verify SCRATCH with AW-before-W, W-before-AW, and partial byte strobes
    await axil_write(dut, REG_SCRATCH, 0xCAFEBABE, stagger_w=2)
    assert await axil_read(dut, REG_SCRATCH) == 0xCAFEBABE
    await axil_write(dut, REG_SCRATCH, 0x12345678, wstrb=0x3, stagger_w=-2)
    assert await axil_read(dut, REG_SCRATCH) == 0xCAFE5678

    # Verify W1P bits in CTRL self-clear on readback & safe no-op pop when empty
    await axil_write(dut, REG_CTRL, CTRL_DET_FIFO_CLEAR)
    assert await axil_read(dut, REG_CTRL) == 0
    await axil_write(dut, REG_DET_FIFO_POP, 1)
    assert (await axil_read(dut, REG_STATUS) & 0xFFFF) == 0x0004
    assert await axil_read(dut, REG_DET_FIFO_META) == 0
    assert await axil_read(dut, REG_DET_FIFO_POW) == 0
    assert await axil_read(dut, REG_DET_FIFO_NOISE) == 0

    cocotb.log.info(
        f"[Test 1 PASS] AXI-Lite R/W & defaults OK: VERSION=0x{ver:08X}, "
        f"GRID_INFO=0x{grid:08X} ({n_range}x{m_pulses})"
    )

    # =========================================================================
    # TEST 2: Internal Echo Gen Mode (src_sel=0, dma_out_mode=0)
    #   4 moving targets + AWGN, 45% m_axis_tready backpressure, 0-LSB parity!
    # =========================================================================
    targets_4 = [
        TargetSpec(range_bin=14, doppler_bin=5, amp_q15=6800, name="T0"),
        TargetSpec(range_bin=27, doppler_bin=11, amp_q15=5600, name="T1"),
        TargetSpec(range_bin=41, doppler_bin=21, amp_q15=5200, name="T2"),
        TargetSpec(range_bin=52, doppler_bin=27, amp_q15=4800, name="T3"),
    ]
    alpha_q8_int = int(round(14.0 * 256))  # 3584
    cfg_internal = RadarEchoConfig(
        n_range=n_range,
        m_pulses=m_pulses,
        n_targets=4,
        noise_amp=noise_amp_for_complex_sigma(0.12),
        noise_shift=0,
        clutter_amp=0,
        prng_seed=0x20261202,
    )

    await axil_write(dut, REG_CFAR_CFG, alpha_q8_int)
    await axil_write(dut, REG_CFAR_MIN_POW, 256)
    await program_echo_targets_axil(dut, cfg_internal, targets_4)

    # Readback spot-check target 2 & CFAR_CFG
    assert await axil_read(dut, REG_CFAR_CFG) == alpha_q8_int
    assert await axil_read(dut, REG_TGT0_BASE + 2 * 12 + 8) == 5200

    # Launch single CPI from internal echo generator
    await axil_write(dut, REG_CTRL, CTRL_ECHO_START_CPI)

    # Capture full 64x32 = 2048-word RDM frame under 45% randomized backpressure
    rdm_words_int, cyc_int = await capture_m_axis_frame(
        dut, max_words=total_cells, stall_prob=0.45, rng_seed=2026
    )
    assert len(rdm_words_int) == total_cells, (
        f"Expected {total_cells} RDM words, got {len(rdm_words_int)}"
    )

    # Wait for CA-CFAR to finish the final drain cycles & update CPI_COUNT
    cpi_cnt = await wait_for_cpi_count(dut, 1)
    echo_cpi_cnt = await axil_read(dut, REG_ECHO_CPI_COUNT)
    st_int = await axil_read(dut, REG_STATUS)

    assert cpi_cnt == 1, f"Expected CPI_COUNT=1, got {cpi_cnt}"
    assert echo_cpi_cnt == 1, f"Expected ECHO_CPI_COUNT=1, got {echo_cpi_cnt}"
    assert ((st_int >> 4) & 1) == 0, "Unexpected det_fifo_overflow!"
    assert ((st_int >> 5) & 1) == 0, "Unexpected axis_tx_overflow!"
    assert ((st_int >> 8) & 0xFF) == 4, f"Expected 4 dets in mailbox, STATUS=0x{st_int:08X}"
    assert ((st_int >> 16) & 0xFFFF) == 4, f"Expected last_cpi_det_count=4, STATUS=0x{st_int:08X}"

    # Pop all detections from AXI-Lite mailbox (checking non-destructive peek first!)
    rtl_dets_int = await drain_det_fifo_axil(dut, check_non_destructive_peek=True)
    assert len(rtl_dets_int) == 4

    # Compare against bit-exact Python golden model
    ref_i, ref_q = generate_echo_cpi_int16(cfg_internal, targets_4)
    ref_res = run_rdm_pipeline_fixed(
        ref_i,
        ref_q,
        win_range_en=False,
        win_doppler_en=False,
        alpha_q8=alpha_q8_int,
        nms_en=True,
    )

    rtl_rdm_2d = np.array(rdm_words_int, dtype=np.int64).reshape(n_range, m_pulses)
    max_rdm_err = int(np.max(np.abs(rtl_rdm_2d - ref_res.rdm_power)))
    assert max_rdm_err == 0, f"Internal echo RDM mismatch! max_err={max_rdm_err} LSB"

    expected_dets_int = [
        {
            "cpi_id": 0,
            "range_bin": d["range_bin"],
            "doppler_bin": d["doppler_bin"],
            "cut_power": d["cut_power"],
            "noise_est": d["noise_est"],
        }
        for d in ref_res.detections
    ]
    assert rtl_dets_int == expected_dets_int, (
        f"Internal echo CFAR mailbox mismatch!\nRTL={rtl_dets_int}\nREF={expected_dets_int}"
    )
    assert sorted((d["range_bin"], d["doppler_bin"]) for d in rtl_dets_int) == sorted(
        (int(t.range_bin), int(t.doppler_bin)) for t in targets_4
    )

    cocotb.log.info(
        f"[Test 2 PASS] Internal EchoGen (src_sel=0): 2048/2048 RDM words 0-LSB exact "
        f"(45% stall, {cyc_int} cyc), 4/4 CFAR mailbox dets 0-LSB exact!"
    )

    # =========================================================================
    # TEST 3: External MM2S Mode (src_sel=1, dma_out_mode=0) + Hann Windowing
    #   Stream Q1.15 CPI in through s_axis with random tvalid gaps & m_axis stalls
    # =========================================================================
    # Soft-reset datapath while selecting external MM2S + Range & Doppler Hann windows
    ctrl_ext = CTRL_SRC_SEL | CTRL_WIN_RANGE_EN | CTRL_WIN_DOPPLER_EN
    await axil_write(dut, REG_CTRL, ctrl_ext | CTRL_SOFT_RESET)
    await RisingEdge(dut.aclk)
    await RisingEdge(dut.aclk)

    assert await axil_read(dut, REG_CPI_COUNT) == 0, "soft_reset did not clear CPI_COUNT!"
    assert await axil_read(dut, REG_ECHO_CPI_COUNT) == 0, "soft_reset did not clear ECHO_CPI_COUNT!"
    assert await axil_read(dut, REG_CTRL) == ctrl_ext, "soft_reset clobbered persistent CTRL bits!"

    alpha_q8_ext = int(round(18.0 * 256))  # 4608 for Hann-windowed RDM
    await axil_write(dut, REG_CFAR_CFG, alpha_q8_ext)
    await axil_write(dut, REG_CFAR_MIN_POW, 0)  # Verify raw un-floored CA-CFAR parity

    targets_3 = [
        TargetSpec(range_bin=16, doppler_bin=6, amp_q15=7500, name="E0"),
        TargetSpec(range_bin=34, doppler_bin=19, amp_q15=6500, name="E1"),
        TargetSpec(range_bin=50, doppler_bin=26, amp_q15=6000, name="E2"),
    ]
    cfg_ext = RadarEchoConfig(
        n_range=n_range,
        m_pulses=m_pulses,
        n_targets=4,
        noise_amp=noise_amp_for_complex_sigma(0.10),
        noise_shift=0,
        clutter_amp=0,
        prng_seed=0xCAFE55AA,
    )
    ext_i, ext_q = generate_echo_cpi_int16(cfg_ext, targets_3)
    ext_words = pack_iq_axis(ext_i, ext_q).ravel().tolist()

    # Drive s_axis (with 30% source bubbles) concurrently with m_axis capture (40% stalls)
    async def drive_s_axis_mm2s(words: list[int]) -> None:
        rng_tx = random.Random(777)
        idx = 0
        total = len(words)
        while idx < total:
            # Randomly insert idle bubbles when not actively holding a beat
            if rng_tx.random() < 0.30:
                dut.s_axis_tvalid.value = 0
                dut.s_axis_tdata.value = 0
                dut.s_axis_tlast.value = 0
                await RisingEdge(dut.aclk)
                continue
            dut.s_axis_tvalid.value = 1
            dut.s_axis_tdata.value = int(words[idx])
            dut.s_axis_tlast.value = 1 if ((idx % n_range) == (n_range - 1)) else 0
            while True:
                await RisingEdge(dut.aclk)
                if int(dut.s_axis_tready.value):
                    idx += 1
                    break
        dut.s_axis_tvalid.value = 0
        dut.s_axis_tdata.value = 0
        dut.s_axis_tlast.value = 0

    tx_task = cocotb.start_soon(drive_s_axis_mm2s(ext_words))
    rdm_words_ext, cyc_ext = await capture_m_axis_frame(
        dut, max_words=total_cells, stall_prob=0.40, rng_seed=888
    )
    await tx_task
    assert len(rdm_words_ext) == total_cells

    cpi_cnt_ext = await wait_for_cpi_count(dut, 1)
    assert cpi_cnt_ext == 1
    assert await axil_read(dut, REG_ECHO_CPI_COUNT) == 0  # Internal echo stayed idle

    rtl_dets_ext = await drain_det_fifo_axil(dut)
    ref_res_ext = run_rdm_pipeline_fixed(
        ext_i,
        ext_q,
        win_range_en=True,
        win_doppler_en=True,
        alpha_q8=alpha_q8_ext,
        nms_en=True,
    )

    rtl_rdm_ext_2d = np.array(rdm_words_ext, dtype=np.int64).reshape(n_range, m_pulses)
    max_ext_err = int(np.max(np.abs(rtl_rdm_ext_2d - ref_res_ext.rdm_power)))
    assert max_ext_err == 0, f"External MM2S RDM mismatch! max_err={max_ext_err} LSB"

    expected_dets_ext = [
        {
            "cpi_id": 0,
            "range_bin": d["range_bin"],
            "doppler_bin": d["doppler_bin"],
            "cut_power": d["cut_power"],
            "noise_est": d["noise_est"],
        }
        for d in ref_res_ext.detections
    ]
    assert rtl_dets_ext == expected_dets_ext, (
        f"External MM2S CFAR mailbox mismatch!\nRTL={rtl_dets_ext}\nREF={expected_dets_ext}"
    )
    assert sorted((d["range_bin"], d["doppler_bin"]) for d in rtl_dets_ext) == sorted(
        (int(t.range_bin), int(t.doppler_bin)) for t in targets_3
    )

    cocotb.log.info(
        f"[Test 3 PASS] External MM2S + Hann (src_sel=1): 2048/2048 RDM words 0-LSB exact "
        f"(30% tx gaps / 40% rx stalls, {cyc_ext} cyc), 3/3 CFAR mailbox dets 0-LSB exact!"
    )

    # =========================================================================
    # TEST 4: Sparse CFAR DMA Mode (dma_out_mode=1)
    #   4a) 4-target CPI -> exact 8-word sparse packet + parallel mailbox parity
    #   4b) 0-detection CPI -> exact 2-word sentinel [0xFFFF_FFFF, 0x0000_0000]
    # =========================================================================
    await axil_write(dut, REG_CTRL, CTRL_DMA_OUT_MODE | CTRL_SOFT_RESET)
    await RisingEdge(dut.aclk)
    await RisingEdge(dut.aclk)

    await axil_write(dut, REG_CFAR_CFG, alpha_q8_int)
    await axil_write(dut, REG_CFAR_MIN_POW, 256)
    await program_echo_targets_axil(dut, cfg_internal, targets_4)

    # 4a) 4-target CPI in sparse DMA mode
    await axil_write(dut, REG_CTRL, CTRL_DMA_OUT_MODE | CTRL_ECHO_START_CPI)
    sparse_words, cyc_sp = await capture_m_axis_frame(
        dut, max_words=64, stall_prob=0.40, rng_seed=3030
    )
    assert len(sparse_words) == 8, f"Expected 8 sparse words (4 dets x 2), got {len(sparse_words)}"

    parsed_sparse = []
    for k in range(0, len(sparse_words), 2):
        w0 = sparse_words[k]
        w1 = sparse_words[k + 1]
        parsed_sparse.append(
            {
                "cpi_id": (w0 >> 24) & 0xFF,
                "doppler_bin": (w0 >> 12) & 0xFFF,
                "range_bin": w0 & 0xFFF,
                "cut_power": w1,
            }
        )

    # Verify sparse DMA packets match BOTH golden model AND AXI-Lite mailbox
    mailbox_dets_sp = await drain_det_fifo_axil(dut)
    mailbox_stripped = [
        {
            "cpi_id": d["cpi_id"],
            "doppler_bin": d["doppler_bin"],
            "range_bin": d["range_bin"],
            "cut_power": d["cut_power"],
        }
        for d in mailbox_dets_sp
    ]
    expected_sp = [
        {
            "cpi_id": 0,
            "doppler_bin": d["doppler_bin"],
            "range_bin": d["range_bin"],
            "cut_power": d["cut_power"],
        }
        for d in ref_res.detections
    ]
    assert parsed_sparse == expected_sp, (
        f"Sparse DMA detections mismatch vs golden!\nRTL={parsed_sparse}\nREF={expected_sp}"
    )
    assert parsed_sparse == mailbox_stripped, "Sparse DMA stream diverged from AXI-Lite mailbox!"

    # 4b) 0-detection empty CPI -> verify clean 2-word sentinel with tlast on word 1
    await axil_write(dut, REG_ECHO_CLUT_TGT, 0)  # Disable all 4 targets & clutter
    await axil_write(dut, REG_ECHO_NOISE_CFG, 0)  # Noiseless empty frame -> 0 detections
    await axil_write(dut, REG_CTRL, CTRL_DMA_OUT_MODE | CTRL_ECHO_START_CPI)
    sentinel_words, cyc_sent = await capture_m_axis_frame(
        dut, max_words=16, stall_prob=0.35, rng_seed=4040
    )
    assert sentinel_words == [0xFFFFFFFF, 0x00000000], (
        f"Expected 0-det sentinel [0xFFFFFFFF, 0x00000000], got {[hex(w) for w in sentinel_words]}"
    )

    cpi_cnt_final = await wait_for_cpi_count(dut, 2)
    st_final = await axil_read(dut, REG_STATUS)
    assert cpi_cnt_final == 2
    assert ((st_final >> 2) & 1) == 1, "Expected det_fifo_empty == 1 after 0-det CPI"
    assert ((st_final >> 16) & 0xFFFF) == 0, f"Expected last_cpi_det_count == 0, STATUS=0x{st_final:08X}"
    assert ((st_final >> 4) & 0x3) == 0, f"Unexpected overflow bit in STATUS=0x{st_final:08X}"

    cocotb.log.info(
        f"[Test 4 PASS] Sparse CFAR DMA (dma_out_mode=1): 4/4 dets (8 words, {cyc_sp} cyc) "
        f"0-LSB exact + 0-det sentinel [0xFFFFFFFF, 0x0000_0000] ({cyc_sent} cyc) OK!"
    )

    # =========================================================================
    # TEST 5: In-PL 3-Pulse Binomial MTI Canceller (CTRL[8] mti_en = 1)
    #   5a) Pure stationary multi-range clutter over MM2S -> exact 0 RDM power
    #   5b) Heavy clutter + 2 moving targets + Hann + backpressure -> 0-LSB
    #       exact parity vs run_rdm_pipeline_fixed(..., mti_en=True) & 2/2 dets
    # =========================================================================
    # 5a) Noiseless multi-range stationary clutter ridge (constant across pulses)
    await axil_write(
        dut,
        REG_CTRL,
        CTRL_SRC_SEL | CTRL_WIN_RANGE_EN | CTRL_WIN_DOPPLER_EN | CTRL_MTI_EN | CTRL_SOFT_RESET,
    )
    await RisingEdge(dut.aclk)
    await RisingEdge(dut.aclk)
    await axil_write(dut, REG_CFAR_CFG, alpha_q8_int)
    await axil_write(dut, REG_CFAR_MIN_POW, 32)
    await axil_write(
        dut,
        REG_CTRL,
        CTRL_SRC_SEL | CTRL_WIN_RANGE_EN | CTRL_WIN_DOPPLER_EN | CTRL_MTI_EN,
    )

    n_idx = np.arange(n_range)[None, :]
    p_idx = np.arange(m_pulses)[:, None]
    # Stationary clutter spanning 3 range tones (identical on every pulse m=0..31)
    clut_1d = (
        6500.0 * np.exp(1j * 2.0 * np.pi * (10.0 * n_idx / n_range + 0.17))
        + 8200.0 * np.exp(1j * 2.0 * np.pi * (28.0 * n_idx / n_range - 0.83))
        + 5100.0 * np.exp(1j * 2.0 * np.pi * (49.0 * n_idx / n_range + 1.41))
    )
    clut_2d = np.repeat(clut_1d, m_pulses, axis=0)
    clut_i = np.clip(np.round(clut_2d.real), -32768, 32767).astype(np.int16)
    clut_q = np.clip(np.round(clut_2d.imag), -32768, 32767).astype(np.int16)
    clut_words = pack_iq_axis(clut_i, clut_q).ravel()

    tx_task_5a = cocotb.start_soon(drive_s_axis_mm2s(clut_words))
    rdm_words_5a, cyc_5a = await capture_m_axis_frame(
        dut, max_words=n_range * m_pulses + 16, stall_prob=0.35, rng_seed=5051
    )
    await tx_task_5a
    rtl_pow_5a = np.array(rdm_words_5a, dtype=np.int64).reshape((n_range, m_pulses))
    assert int(np.max(rtl_pow_5a)) == 0, (
        f"Expected exact 0 RDM power on pure stationary clutter with CTRL[8] mti_en=1, "
        f"got max={int(np.max(rtl_pow_5a))}"
    )

    # 5b) Heavy stationary clutter + 2 moving targets + AWGN (both Hann + MTI on)
    rng_5b = np.random.default_rng(5555)
    iq_5b = clut_2d.copy()
    iq_5b += 3800.0 * np.exp(
        1j * (2.0 * np.pi * (18.0 * n_idx / n_range + 10.0 * p_idx / m_pulses) + 0.5)
    )
    iq_5b += 3200.0 * np.exp(
        1j * (2.0 * np.pi * (44.0 * n_idx / n_range + 22.0 * p_idx / m_pulses) - 0.9)
    )
    iq_5b += 420.0 * (
        rng_5b.standard_normal((m_pulses, n_range))
        + 1j * rng_5b.standard_normal((m_pulses, n_range))
    )
    iq_5b_i = np.clip(np.round(iq_5b.real), -32768, 32767).astype(np.int16)
    iq_5b_q = np.clip(np.round(iq_5b.imag), -32768, 32767).astype(np.int16)
    words_5b = pack_iq_axis(iq_5b_i, iq_5b_q).ravel()

    ref_5b = run_rdm_pipeline_fixed(
        iq_5b_i,
        iq_5b_q,
        win_range_en=True,
        win_doppler_en=True,
        alpha_q8=alpha_q8_int,
        nms_en=True,
        mti_en=True,
    )
    ref_5b_dets = [d for d in ref_5b.detections if d["cut_power"] >= 32]

    tx_task_5b = cocotb.start_soon(drive_s_axis_mm2s(words_5b))
    rdm_words_5b, cyc_5b = await capture_m_axis_frame(
        dut, max_words=n_range * m_pulses + 16, stall_prob=0.40, rng_seed=5252
    )
    await tx_task_5b

    assert len(rdm_words_5b) == n_range * m_pulses
    rtl_pow_5b = np.array(rdm_words_5b, dtype=np.int64).reshape((n_range, m_pulses))
    diff_5b = int(np.max(np.abs(rtl_pow_5b - ref_5b.rdm_power)))
    assert diff_5b == 0, f"In-PL MTI RDM power mismatch: max_err={diff_5b}"

    await wait_for_cpi_count(dut, 2)
    mb_5b = await drain_det_fifo_axil(dut)
    assert len(mb_5b) == len(ref_5b_dets) and len(mb_5b) == 2, (
        f"In-PL MTI expected 2 moving-target dets, got RTL={mb_5b}, REF={ref_5b_dets}"
    )
    for got, exp in zip(mb_5b, ref_5b_dets):
        assert got["range_bin"] == exp["range_bin"]
        assert got["doppler_bin"] == exp["doppler_bin"]
        assert got["cut_power"] == exp["cut_power"]
        assert got["noise_est"] == exp["noise_est"]

    # Confirm zero-Doppler bin DC power was crushed (> 40 dB below moving target peak)
    dc_max = int(np.max(rtl_pow_5b[:, 0]))
    tgt_max = int(np.max(rtl_pow_5b))
    assert dc_max * 10000 < tgt_max, (
        f"Expected >40 dB DC clutter suppression with MTI on, got dc_max={dc_max}, tgt_max={tgt_max}"
    )

    cocotb.log.info(
        f"[Test 5 PASS] In-PL 3-Pulse MTI (CTRL[8]=1): pure-clutter max=0 ({cyc_5a} cyc), "
        f"clutter+2tgt 2048/2048 RDM 0-LSB exact ({cyc_5b} cyc), 2/2 dets exact, "
        f"dc_max={dc_max} vs tgt_max={tgt_max}!"
    )

    # =========================================================================
    # TEST 6: Selectable 2D CFAR Modes (CFAR_CFG[18:17] = 0:CA, 1:GO, 2:SO, 3:OS-MED)
    #   Verify exact 0-LSB detection + noise_est parity across all 4 modes on
    #   a clutter-edge + closely-spaced-target RDM over MM2S!
    # =========================================================================
    rng_6 = np.random.default_rng(6060)
    iq_6 = 380.0 * (
        rng_6.standard_normal((m_pulses, n_range))
        + 1j * rng_6.standard_normal((m_pulses, n_range))
    )
    # Clutter edge at Doppler bin 0 + closely spaced target pair (r=22, d=10 & r=22, d=14)
    iq_6 += 5200.0 * np.exp(1j * 2.0 * np.pi * (22.0 * n_idx / n_range))
    iq_6 += 3100.0 * np.exp(1j * 2.0 * np.pi * (22.0 * n_idx / n_range + 10.0 * p_idx / m_pulses))
    iq_6 += 2600.0 * np.exp(1j * 2.0 * np.pi * (22.0 * n_idx / n_range + 14.0 * p_idx / m_pulses))
    iq_6 += 2800.0 * np.exp(1j * 2.0 * np.pi * (44.0 * n_idx / n_range + 24.0 * p_idx / m_pulses))
    iq_6_i = np.clip(np.round(iq_6.real), -32768, 32767).astype(np.int16)
    iq_6_q = np.clip(np.round(iq_6.imag), -32768, 32767).astype(np.int16)
    words_6 = pack_iq_axis(iq_6_i, iq_6_q).ravel()

    mode_det_counts = {}
    for cfar_mode, mname in ((0, "CA"), (1, "GO"), (2, "SO"), (3, "OS-MED")):
        await axil_write(
            dut, REG_CTRL, CTRL_SRC_SEL | CTRL_WIN_RANGE_EN | CTRL_WIN_DOPPLER_EN | CTRL_SOFT_RESET
        )
        await RisingEdge(dut.aclk)
        await RisingEdge(dut.aclk)
        await axil_write(dut, REG_CFAR_CFG, (alpha_q8_int & 0xFFFF) | ((cfar_mode & 0x3) << 17))
        await axil_write(dut, REG_CFAR_MIN_POW, 32)
        await axil_write(dut, REG_CTRL, CTRL_SRC_SEL | CTRL_WIN_RANGE_EN | CTRL_WIN_DOPPLER_EN)

        tx_task_6 = cocotb.start_soon(drive_s_axis_mm2s(words_6))
        rdm_w6, _ = await capture_m_axis_frame(
            dut, max_words=n_range * m_pulses + 16, stall_prob=0.25, rng_seed=6100 + cfar_mode
        )
        await tx_task_6
        await wait_for_cpi_count(dut, 1)
        mb_6 = await drain_det_fifo_axil(dut)

        ref_6 = run_rdm_pipeline_fixed(
            iq_6_i, iq_6_q,
            win_range_en=True, win_doppler_en=True,
            alpha_q8=alpha_q8_int, nms_en=True, cfar_mode=cfar_mode,
        )
        ref_6_dets = [d for d in ref_6.detections if d["cut_power"] >= 32]
        assert len(mb_6) == len(ref_6_dets), (
            f"CFAR mode {mname} count mismatch: RTL={len(mb_6)} REF={len(ref_6_dets)}"
        )
        for got, exp in zip(mb_6, ref_6_dets):
            assert got["range_bin"] == exp["range_bin"]
            assert got["doppler_bin"] == exp["doppler_bin"]
            assert got["cut_power"] == exp["cut_power"]
            assert got["noise_est"] == exp["noise_est"], (
                f"CFAR mode {mname} noise_est mismatch at ({got['range_bin']},{got['doppler_bin']}): "
                f"RTL={got['noise_est']} REF={exp['noise_est']}"
            )
        mode_det_counts[mname] = len(mb_6)

    assert mode_det_counts["GO"] <= mode_det_counts["CA"] <= mode_det_counts["SO"], (
        f"Expected GO <= CA <= SO det count monotonicity, got {mode_det_counts}"
    )
    cocotb.log.info(
        f"[Test 6 PASS] Selectable 2D CFAR Modes (CFAR_CFG[18:17]): 0-LSB exact across all 4 modes! "
        f"Det counts = {mode_det_counts}"
    )


def test_stage2_axis_wrap():
    """Run cocotb + Verilator verification of radar_rf_axis_wrap (64x32)."""
    runner = get_runner("verilator")
    runner.build(
        verilog_sources=[
            REPO_ROOT / "rtl" / "common" / "sv_axil_slave_if.sv",
            REPO_ROOT / "rtl" / "common" / "sv_sync_fifo.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "sv_radar_echo_gen.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "sv_fft_radix2.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "sv_bram_corner_turn.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "sv_ca_cfar_2d.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "sv_radar_rdm_cfar_top.sv",
            REPO_ROOT / "rtl" / "radar_rf" / "radar_rf_axis_wrap.sv",
        ],
        hdl_toplevel="radar_rf_axis_wrap",
        parameters={"N_RANGE": 64, "M_PULSES": 32},
        build_dir=REPO_ROOT / "sim" / "sim_build" / "stage2_axis",
        build_args=["--sv", "-Wall"],
        always=True,
    )
    runner.test(
        hdl_toplevel="radar_rf_axis_wrap",
        test_module="test_stage2_axis",
        extra_env={"PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'sim'}"},
    )
