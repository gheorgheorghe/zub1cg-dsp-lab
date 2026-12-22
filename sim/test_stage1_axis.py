"""cocotb + Verilator verification of Stage 1.4 AXI4-Lite + AXI4-Stream wrapper."""

import math
from pathlib import Path
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
try:
    from cocotb_tools.runner import get_runner
except ImportError:
    from cocotb.runner import get_runner


def to_s36(val: float, frac: int) -> tuple[int, int]:
    q = int(round(val * (1 << frac))) & ((1 << 36) - 1)
    return q & 0xFFFFFFFF, (q >> 32) & 0xF


def to_s24(val: float, frac: int) -> int:
    return int(round(val * (1 << frac))) & 0xFFFFFF


def from_s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


async def axil_write(dut, addr: int, data: int):
    dut.s_axi_awaddr.value = addr
    dut.s_axi_awvalid.value = 1
    dut.s_axi_wdata.value = data & 0xFFFFFFFF
    dut.s_axi_wstrb.value = 0xF
    dut.s_axi_wvalid.value = 1
    dut.s_axi_bready.value = 1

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

    while not dut.s_axi_bvalid.value:
        await RisingEdge(dut.aclk)
    await RisingEdge(dut.aclk)
    dut.s_axi_bready.value = 0


async def axil_read(dut, addr: int) -> int:
    dut.s_axi_araddr.value = addr
    dut.s_axi_arvalid.value = 1
    dut.s_axi_rready.value = 1
    while True:
        await RisingEdge(dut.aclk)
        if dut.s_axi_arvalid.value and dut.s_axi_arready.value:
            dut.s_axi_arvalid.value = 0
            break
    while not dut.s_axi_rvalid.value:
        await RisingEdge(dut.aclk)
    val = int(dut.s_axi_rdata.value)
    await RisingEdge(dut.aclk)
    dut.s_axi_rready.value = 0
    return val


@cocotb.test()
async def tb_stage1_axil_and_axis_telemetry(dut):
    """Configure DRG preset over AXI4-Lite and capture 8-word AXI4-Stream DMA frames."""
    cocotb.start_soon(Clock(dut.aclk, 10, units="ns").start())

    dut.aresetn.value = 0
    dut.s_axi_awvalid.value = 0
    dut.s_axi_wvalid.value = 0
    dut.s_axi_bready.value = 0
    dut.s_axi_arvalid.value = 0
    dut.s_axi_rready.value = 0
    dut.s_axis_tdata.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.m_axis_tready.value = 1

    for _ in range(5):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    await RisingEdge(dut.aclk)

    # 1. Verify Stage 1 v4 VERSION register (0xEC)
    ver = await axil_read(dut, 0xEC)
    assert ver == 0x5A550104, f"Unexpected VERSION: 0x{ver:08X}"

    # 2. Program DRG 11 kHz Q=100k parameters over AXI-Lite (fs = 1 MHz)
    fs = 1_000_000.0
    dt = 1.0 / fs
    f0 = 11_000.0
    w0 = 2.0 * math.pi * f0
    ag = 0.40
    k_xy = 2.0 * ag * (120.0 * math.pi / 180.0)

    await axil_write(dut, 0x04, (6 << 16) | 50)          # lpf_shift=6, decim=50 -> 400 ticks across 8 frames
    await axil_write(dut, 0x08, 4)                       # 4 frames (32 words) per TLAST burst
    await axil_write(dut, 0x0C, int(round((f0 / fs) * (2**32))))
    await axil_write(dut, 0x10, 1 << 22)                 # DX setpoint = 1.0

    # Stage 1 v2 High-Q gains (Q2.22 err -> 32-bit Q10.22 out / 40b NCO, GAIN_FRAC = 14)
    pll_scale = (2**40 / (2.0 * math.pi * fs)) / (2**22)
    await axil_write(dut, 0x1C, to_s24(600.0 * pll_scale, 14))
    await axil_write(dut, 0x20, to_s24(150_000.0 * dt * pll_scale, 14))
    await axil_write(dut, 0x24, to_s24(160.0, 14))
    await axil_write(dut, 0x28, to_s24(5_000.0 * dt, 14))
    await axil_write(dut, 0x2C, to_s24(240.0, 14))
    await axil_write(dut, 0x30, to_s24(12_000.0 * dt, 14))
    await axil_write(dut, 0x34, to_s24(240.0, 14))
    await axil_write(dut, 0x38, to_s24(12_000.0 * dt, 14))

    # Plant cos/sin (36-bit Q2.34)
    for addr_lo, val in [
        (0x54, math.cos(w0 * dt)),
        (0x5C, math.sin(w0 * dt)),
        (0x64, math.cos(2 * math.pi * (f0 + 0.5) * dt)),
        (0x6C, math.sin(2 * math.pi * (f0 + 0.5) * dt)),
    ]:
        lo, hi = to_s36(val, 34)
        await axil_write(dut, addr_lo, lo)
        await axil_write(dut, addr_lo + 4, hi)

    # Plant high-Q kick coefficients (36-bit Q-6.42)
    for addr_lo, val in [
        (0x74, 0.5 * (w0 / 100_000.0) * dt),
        (0x7C, 0.5 * (w0 / 95_000.0) * dt),
        (0x84, 0.5 * k_xy * dt),
        (0x8C, 0.0),
        (0x94, 0.5 * (2.0 * ag * (100.0 * math.pi / 180.0)) * dt),
    ]:
        lo, hi = to_s36(val, 42)
        await axil_write(dut, addr_lo, lo)
        await axil_write(dut, addr_lo + 4, hi)

    lo_dt, hi_dt = to_s36(0.5 * dt, 36)
    await axil_write(dut, 0x9C, lo_dt)
    await axil_write(dut, 0xA0, hi_dt)

    # Preload vx = 1.0 in Q4.44 (1 << 44 -> lo=0, hi=0x1000) and pulse state_load + pi_load
    await axil_write(dut, 0x44, 0)
    await axil_write(dut, 0x48, 0)
    await axil_write(dut, 0x4C, 0)
    await axil_write(dut, 0x50, 0x1000)
    await axil_write(dut, 0x40, int(round((w0 / 100_000.0) * (1 << 22))) & 0xFFFFFFFF)
    await axil_write(dut, 0x00, 0xDE)  # state_load=1, pi_load=1, loops=1, run=0
    await axil_write(dut, 0x00, 0x1F)  # run=1, PLL/AGC/CLQ/FTR enabled

    # 3. Capture 2 complete bursts = 8 frames = 64 words and check TLAST at words 31 and 63
    words = []
    tlasts = []
    while len(words) < 64:
        await RisingEdge(dut.aclk)
        if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
            words.append(from_s32(int(dut.m_axis_tdata.value)))
            tlasts.append(int(dut.m_axis_tlast.value))

    tlast_idx = [i for i, v in enumerate(tlasts) if v == 1]
    assert tlast_idx == [31, 63], f"Unexpected TLAST positions: {tlast_idx}"

    # Verify AXI-Lite RO telemetry registers are alive and non-zero
    frame_cnt = await axil_read(dut, 0xE8)
    status = await axil_read(dut, 0xE4)
    dx_ro = from_s32(await axil_read(dut, 0xC0)) / float(1 << 22)
    cocotb.log.info(f"Stage 1 AXI wrap OK: frames={frame_cnt}, status=0x{status:08X}, DX_RO={dx_ro:.4f}")
    assert frame_cnt >= 8
    assert (status & 0xFFFF0000) == 0x00010000
    assert (status & 0x8) == 0, "Telemetry stream overflowed!"
    assert dx_ro > 0.5, f"Expected settled DX_RO > 0.5, got {dx_ro:.4f}"
    # Verify AXI-Stream word 0 of frame 7 (words[56]) matches DX_RO scale
    dx_stream_last = words[56] / float(1 << 22)
    assert abs(dx_stream_last - dx_ro) < 0.02

    # 4. Verify Stage 1.5 PRNG thermal/ADC/RRW noise registers (0xA4..0xAC)
    await axil_write(dut, 0xA4, (400 << 16) | 2000)   # adc_amp=400, force_amp=2000
    await axil_write(dut, 0xA8, 0x12345678)            # custom PRNG seed
    await axil_write(dut, 0xAC, 50)                    # rrw_step_amp=50
    assert await axil_read(dut, 0xA4) == ((400 << 16) | 2000)
    assert await axil_read(dut, 0xA8) == 0x12345678
    assert await axil_read(dut, 0xAC) == 50

    # Capture 2 more bursts with noise enabled and verify pickoff/telemetry stays live & bounded
    noisy_words = []
    while len(noisy_words) < 64:
        await RisingEdge(dut.aclk)
        if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
            noisy_words.append(from_s32(int(dut.m_axis_tdata.value)))
    dx_noisy = [noisy_words[i * 8] / float(1 << 22) for i in range(8)]
    ftr_noisy = [noisy_words[i * 8 + 7] / float(1 << 22) for i in range(8)]
    cocotb.log.info(f"Stage 1.5 PRNG noise OK: DX_mean={sum(dx_noisy)/8:.4f}, FTR_span={max(ftr_noisy)-min(ftr_noisy):.4f}")
    assert 0.5 < (sum(dx_noisy) / 8.0) < 1.5
    assert (max(ftr_noisy) - min(ftr_noisy)) > 0.0

    # 5. Verify Stage 1 v3 Turbo TICK_DIV=58 (reg 0x04[31:24]) + Free Ringdown (enable_agc=0)
    # Program faster Q=500 damping temporarily so 400 us shows an unmistakable ~3% free decay!
    lo_q, hi_q = to_s36(0.5 * (w0 / 500.0) * dt, 42)
    await axil_write(dut, 0x74, lo_q)
    await axil_write(dut, 0x78, hi_q)
    await axil_write(dut, 0x04, (58 << 24) | (6 << 16) | 50)
    await axil_write(dut, 0xA4, 0)  # noiseless ringdown check
    await axil_write(dut, 0x00, 0x0401)  # raw_host_mode=1, run=1, PLL=AGC=CLQ=FTR=0 (pure free decay!)
    clk_start = cocotb.utils.get_sim_time(units="ns")
    rd_words = []
    while len(rd_words) < 64:  # 8 frames = 400 physics ticks
        await RisingEdge(dut.aclk)
        if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
            rd_words.append(from_s32(int(dut.m_axis_tdata.value)))
    clk_elapsed_ns = cocotb.utils.get_sim_time(units="ns") - clk_start
    # 400 ticks * 58 clocks/tick * 10 ns/clk = 232,000 ns (vs 400,000 ns at default 100!)
    assert clk_elapsed_ns < 255_000, f"Turbo TICK_DIV=58 did not accelerate! elapsed={clk_elapsed_ns} ns"
    amp_rd0 = math.hypot(rd_words[0], rd_words[1]) / float(1 << 22)
    amp_rd7 = math.hypot(rd_words[56], rd_words[57]) / float(1 << 22)
    cocotb.log.info(f"Stage 1 v3 Turbo+Ringdown OK: elapsed={clk_elapsed_ns/1e3:.1f} us, |a| decay {amp_rd0:.5f} -> {amp_rd7:.5f}")
    assert amp_rd7 < amp_rd0 * 0.992, f"Expected >0.8% free ringdown decay! {amp_rd0:.5f} -> {amp_rd7:.5f}"

    # 6. Verify Stage 1 v4 SelfCal/Dynamics registers (0xB0..0xBC) + Slew-Aware CLQ Freeze (CTRL[11])
    phi_base_q22 = int(round((1.5 * math.pi / 180.0) * (1 << 22))) & 0xFFFFFF
    phi_freqco = 5584  # ~ +0.020 deg/Hz
    slew_thr_q22 = 400 # very sensitive threshold so a +500 dps kick immediately trips clq_slew_hold!
    clq_dec_k = 0
    await axil_write(dut, 0xB0, phi_base_q22)
    await axil_write(dut, 0xB4, phi_freqco)
    await axil_write(dut, 0xB8, slew_thr_q22)
    await axil_write(dut, 0xBC, clq_dec_k)
    assert (await axil_read(dut, 0xB0)) == phi_base_q22
    assert (await axil_read(dut, 0xB4)) == phi_freqco
    assert (await axil_read(dut, 0xB8)) == slew_thr_q22
    assert (await axil_read(dut, 0xBC)) == clq_dec_k

    # Re-enable loops with CTRL[11]=clq_slew_freeze_en=1 and inject a sharp +500 dps Coriolis kick
    lo_q100k, hi_q100k = to_s36(0.5 * (w0 / 100_000.0) * dt, 42)
    await axil_write(dut, 0x74, lo_q100k); await axil_write(dut, 0x78, hi_q100k)
    lo_cor, hi_cor = to_s36(0.5 * (2.0 * ag * (500.0 * math.pi / 180.0)) * dt, 42)
    await axil_write(dut, 0x94, lo_cor); await axil_write(dut, 0x98, hi_cor)
    await axil_write(dut, 0x00, 0x081F)  # CTRL[11]=clq_slew_freeze_en, run=1, PLL/AGC/CLQ/FTR=1
    slew_seen = False
    for _ in range(40):
        for _ in range(150):
            await RisingEdge(dut.aclk)
        st = await axil_read(dut, 0xE4)
        if st & (1 << 4):
            slew_seen = True
            break
    cocotb.log.info(f"Stage 1 v4 SelfCal/Slew-Freeze OK: STATUS=0x{st:08X}, slew_hold_seen={slew_seen}")
    assert slew_seen, "Expected STATUS[4] (clq_slew_hold) to assert under +500 dps kick!"

    # 7. Verify 3-Axis Parallel DRG Triad Mode (CTRL[12]=triad_en, CTRL[14:13]=axis_sel, 24-word/frame S2MM)
    assert ((st >> 8) & 0xFF) == 3, f"Expected STATUS[15:8]==3 axes, got {(st >> 8) & 0xFF}"
    # Soft-reset cores, then broadcast-configure all 3 axes (axis_sel=3 -> CTRL[14:13]=2'b11 = 0x6000)
    await axil_write(dut, 0x00, 0x6020)  # soft_rst=1, axis_sel=3
    await axil_write(dut, 0x00, 0x601E)  # soft_rst=0, axis_sel=3 (broadcast), PLL/AGC/CLQ/FTR enabled
    await axil_write(dut, 0x04, (32 << 24) | (6 << 16) | 50)  # Turbo tick_div=32, lpf_shift=6, decim=50
    await axil_write(dut, 0x08, 2)       # 2 frames (48 words) per TLAST burst
    await axil_write(dut, 0x0C, int(round((f0 / fs) * (2**32))))
    for addr_lo, val in [
        (0x54, math.cos(w0 * dt)),
        (0x5C, math.sin(w0 * dt)),
        (0x64, math.cos(2 * math.pi * (f0 + 0.5) * dt)),
        (0x6C, math.sin(2 * math.pi * (f0 + 0.5) * dt)),
    ]:
        lo, hi = to_s36(val, 34)
        await axil_write(dut, addr_lo, lo)
        await axil_write(dut, addr_lo + 4, hi)
    for addr_lo, val in [
        (0x74, 0.5 * (w0 / 100_000.0) * dt),
        (0x7C, 0.5 * (w0 / 95_000.0) * dt),
        (0x84, 0.5 * k_xy * dt),
        (0x8C, 0.0),
    ]:
        lo, hi = to_s36(val, 42)
        await axil_write(dut, addr_lo, lo)
        await axil_write(dut, addr_lo + 4, hi)
    await axil_write(dut, 0xB0, 0)  # clear drive_phi_base across all 3 axes

    # Program independent angular rates per axis: Axis 0 = +120 dps, Axis 1 = -80 dps, Axis 2 = +30 dps
    for ax_id, rate_dps in [(0, 120.0), (1, -80.0), (2, 30.0)]:
        await axil_write(dut, 0x00, (ax_id << 13) | 0x001E)
        lo_c, hi_c = to_s36(0.5 * (2.0 * ag * (rate_dps * math.pi / 180.0)) * dt, 42)
        await axil_write(dut, 0x94, lo_c)
        await axil_write(dut, 0x98, hi_c)

    # Preload state & PI on ALL 3 axes (axis_sel=3) then start 3-Axis Triad Turbo (CTRL[12]=1, run=1)
    await axil_write(dut, 0x00, 0x60DE)  # axis_sel=3, state_load=1, pi_load=1
    await axil_write(dut, 0x00, 0x101F)  # triad_en=1, run=1, PLL/AGC/CLQ/FTR=1, axis_sel=0

    # Capture 20 triad frames (480 words = 1000 ticks @ Turbo div=32) so all 3 FTR loops separate cleanly
    triad_words = []
    triad_tlasts = []
    while len(triad_words) < 480:
        await RisingEdge(dut.aclk)
        if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
            triad_words.append(from_s32(int(dut.m_axis_tdata.value)))
            triad_tlasts.append(int(dut.m_axis_tlast.value))

    # TLAST must fire every 48 words (2 frames x 24 words)
    triad_tlast_idx = [i for i, v in enumerate(triad_tlasts) if v == 1]
    assert triad_tlast_idx[:4] == [47, 95, 143, 191], f"Bad triad TLAST: {triad_tlast_idx[:4]}"

    # Extract final frame's 3-axis DX and FTR outputs (words 456..479)
    last_f = triad_words[-24:]
    dx3 = [last_f[a * 8 + 0] / float(1 << 22) for a in range(3)]
    ftr3 = [last_f[a * 8 + 7] / float(1 << 22) for a in range(3)]
    st_triad = await axil_read(dut, 0xE4)
    cocotb.log.info(
        f"3-Axis Triad Turbo OK: STATUS=0x{st_triad:08X}, DX={[round(v,3) for v in dx3]}, "
        f"FTR={[round(v,4) for v in ftr3]}"
    )
    assert (st_triad & 0x8) == 0, "Triad stream overflowed!"
    assert (st_triad & (1 << 5)) != 0, "Expected STATUS[5] (triad_en) set!"
    assert all(0.5 < d < 1.5 for d in dx3), f"Expected all 3 axes locked DX~1.0, got {dx3}"
    # Verify independent rate separation: Axis 0 (+120 dps) > Axis 2 (+30 dps) > Axis 1 (-80 dps)
    assert ftr3[0] > ftr3[2] > ftr3[1], f"Expected FTR ordering X(+120) > Z(+30) > Y(-80), got {ftr3}"

    # 8. Verify Bidirectional 3-Axis Triad MM2S + S2MM Rate Streaming (CTRL[8]=stream_rate_en | CTRL[12]=triad_en)
    mm2s_rates = [-100.0, 150.0, -40.0]
    mm2s_words_per_frame = [
        int(round(0.5 * (2.0 * ag * (r * math.pi / 180.0)) * dt * (1 << 42))) & 0xFFFFFFFF
        for r in mm2s_rates
    ]
    n_mm2s_frames = 45
    tx_queue = mm2s_words_per_frame * n_mm2s_frames
    tx_idx = 0

    # Enable stream_rate_en (CTRL[8]) + triad_en (CTRL[12]) + run (CTRL[0])
    await axil_write(dut, 0x00, 0x111F)
    mm2s_rx_words = []
    dut.s_axis_tvalid.value = 1
    dut.s_axis_tdata.value = tx_queue[0]
    dut.s_axis_tlast.value = 0

    while len(mm2s_rx_words) < n_mm2s_frames * 24:
        await RisingEdge(dut.aclk)
        if dut.s_axis_tvalid.value and dut.s_axis_tready.value:
            tx_idx += 1
            if tx_idx < len(tx_queue):
                dut.s_axis_tdata.value = tx_queue[tx_idx]
                dut.s_axis_tlast.value = 1 if (tx_idx == len(tx_queue) - 1) else 0
            else:
                dut.s_axis_tvalid.value = 0
                dut.s_axis_tlast.value = 0
        if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
            mm2s_rx_words.append(from_s32(int(dut.m_axis_tdata.value)))

    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    last_mm2s = mm2s_rx_words[-24:]
    ftr_mm2s = [last_mm2s[a * 8 + 7] / float(1 << 22) for a in range(3)]
    st_mm2s = await axil_read(dut, 0xE4)
    cocotb.log.info(
        f"3-Axis Triad MM2S+S2MM OK: tx_consumed={tx_idx}/{len(tx_queue)}, "
        f"STATUS=0x{st_mm2s:08X}, FTR={[round(v,4) for v in ftr_mm2s]}"
    )
    assert tx_idx >= (n_mm2s_frames - 1) * 3, f"MM2S rate words not consumed: {tx_idx}/{len(tx_queue)}"
    assert (st_mm2s & 0x8) == 0, "Triad MM2S stream overflowed!"
    # Verify reversed MM2S rate separation: Y (+150) > Z (-40) > X (-100)
    assert ftr_mm2s[1] > ftr_mm2s[2] > ftr_mm2s[0], (
        f"Expected MM2S FTR ordering Y(+150) > Z(-40) > X(-100), got {ftr_mm2s}"
    )


@cocotb.test()
async def tb_stage1_ctrl10_notch_2f0(dut):
    """Verify opt-in CTRL[10] zero-DSP 22 kHz comb notch rejects 2*f0 ripple at decim=1000 (osr=1)."""
    cocotb.start_soon(Clock(dut.aclk, 10, units="ns").start())

    dut.aresetn.value = 0
    dut.s_axi_awvalid.value = 0
    dut.s_axi_wvalid.value = 0
    dut.s_axi_bready.value = 0
    dut.s_axi_arvalid.value = 0
    dut.s_axi_rready.value = 0
    dut.s_axis_tdata.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.m_axis_tready.value = 1

    for _ in range(5):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    await RisingEdge(dut.aclk)

    fs = 1_000_000.0
    dt = 1.0 / fs
    f0 = 11_000.0
    w0 = 2.0 * math.pi * f0
    ag = 0.40
    k_xy = 2.0 * ag * (120.0 * math.pi / 180.0)
    pll_scale = (2**40 / (2.0 * math.pi * fs)) / (2**22)

    # Configure Axis 0 at lpf_shift=6 (fast settle + strong visible 22 kHz ripple) & decim=1000 (1 kHz osr=1!)
    await axil_write(dut, 0x00, 0x0020)  # soft_rst=1
    await axil_write(dut, 0x00, 0x001E)  # soft_rst=0, PLL/AGC/CLQ/FTR enabled
    await axil_write(dut, 0x04, (32 << 24) | (6 << 16) | 1000)  # tick_div=32, lpf_shift=6, decim=1000
    await axil_write(dut, 0x08, 4)
    await axil_write(dut, 0x0C, int(round((f0 / fs) * (2**32))))
    await axil_write(dut, 0x10, 1 << 22)
    await axil_write(dut, 0x1C, to_s24(800.0 * pll_scale, 14))
    await axil_write(dut, 0x20, to_s24(200_000.0 * dt * pll_scale, 14))
    await axil_write(dut, 0x24, to_s24(160.0, 14))
    await axil_write(dut, 0x28, to_s24(5_000.0 * dt, 14))
    await axil_write(dut, 0x2C, to_s24(240.0, 14))
    await axil_write(dut, 0x30, to_s24(12_000.0 * dt, 14))
    await axil_write(dut, 0x34, to_s24(240.0, 14))
    await axil_write(dut, 0x38, to_s24(12_000.0 * dt, 14))

    for addr_lo, val in [
        (0x54, math.cos(w0 * dt)),
        (0x5C, math.sin(w0 * dt)),
        (0x64, math.cos(w0 * dt)),
        (0x6C, math.sin(w0 * dt)),
    ]:
        lo, hi = to_s36(val, 34)
        await axil_write(dut, addr_lo, lo)
        await axil_write(dut, addr_lo + 4, hi)
    for addr_lo, val in [
        (0x74, 0.5 * (w0 / 100_000.0) * dt),
        (0x7C, 0.5 * (w0 / 95_000.0) * dt),
        (0x84, 0.5 * k_xy * dt),
        (0x8C, 0.0),
        (0x94, 0.0),
    ]:
        lo, hi = to_s36(val, 42)
        await axil_write(dut, addr_lo, lo)
        await axil_write(dut, addr_lo + 4, hi)
    lo_dt, hi_dt = to_s36(0.5 * dt, 36)
    await axil_write(dut, 0x9C, lo_dt)
    await axil_write(dut, 0xA0, hi_dt)

    # Preload vx=1.0, agc_init, and run with CTRL[10]=0 first (raw point-sampled decim=1000)
    await axil_write(dut, 0x44, 0)
    await axil_write(dut, 0x48, 0)
    await axil_write(dut, 0x4C, 0)
    await axil_write(dut, 0x50, 0x1000)
    await axil_write(dut, 0x40, int(round((w0 / 100_000.0) * (1 << 22))) & 0xFFFFFFFF)
    await axil_write(dut, 0x00, 0x00DE)  # state_load + pi_load
    await axil_write(dut, 0x00, 0x001F)  # run=1, CTRL[10]=0 (notch OFF)

    async def capture_frames(n_frames: int) -> list[list[int]]:
        frames = []
        cur = []
        while len(frames) < n_frames:
            await RisingEdge(dut.aclk)
            if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
                cur.append(from_s32(int(dut.m_axis_tdata.value)))
                if len(cur) == 8:
                    frames.append(cur)
                    cur = []
        return frames

    # Settle 12 ms (12 frames @ 1 kHz), then measure raw aliased |dy| across 4 frames
    _ = await capture_frames(12)
    f_raw = await capture_frames(4)
    dy_raw = sum(abs(fr[1]) for fr in f_raw) / (len(f_raw) * float(1 << 22))
    dx_raw = sum(fr[0] for fr in f_raw) / (len(f_raw) * float(1 << 22))

    # Enable CTRL[10]=1 (0x041F = zero-DSP 22 kHz comb notch ON) and capture 4 frames
    await axil_write(dut, 0x00, 0x041F)
    f_notch = await capture_frames(4)
    dy_notch = sum(abs(fr[1]) for fr in f_notch) / (len(f_notch) * float(1 << 22))
    dx_notch = sum(fr[0] for fr in f_notch) / (len(f_notch) * float(1 << 22))

    ratio = dy_raw / max(dy_notch, 1e-12)
    rej_db = 20.0 * math.log10(max(ratio, 1.0))
    cocotb.log.info(
        f"CTRL[10] 22 kHz Comb Notch @ decim=1000 (osr=1): "
        f"dy_raw={dy_raw:.3e} -> dy_notch={dy_notch:.3e} ({ratio:.1f}x = {rej_db:.1f} dB) | "
        f"dx={dx_raw:.5f} -> {dx_notch:.5f}"
    )
    assert dy_raw > 5e-4, f"Expected strong 22 kHz aliased dy ripple at lpf_shift=6, got {dy_raw:.3e}"
    assert rej_db > 35.0, f"Expected >35 dB 22 kHz ripple rejection with CTRL[10]=1, got {rej_db:.1f} dB"
    assert abs(dx_notch - dx_raw) < 0.01, f"Notch perturbed DC DX amplitude: {dx_raw:.5f} vs {dx_notch:.5f}"


@cocotb.test()
async def tb_stage1_predecim_boxcar(dut):
    """Verify REG_DECIM[23:20] zero-DSP pre-decimation boxcar (exact DC gain & wideband noise cut)."""
    cocotb.start_soon(Clock(dut.aclk, 10, units="ns").start())
    dut.aresetn.value = 0
    dut.s_axi_awvalid.value = 0
    dut.s_axi_wvalid.value = 0
    dut.s_axi_bready.value = 1
    dut.s_axi_arvalid.value = 0
    dut.s_axi_rready.value = 1
    dut.m_axis_tready.value = 1
    dut.s_axis_tdata.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    for _ in range(5):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    await RisingEdge(dut.aclk)

    fs = 1_000_000.0
    dt = 1.0 / fs
    f0 = 11_000.0
    w0 = 2.0 * math.pi * f0
    ag = 0.80
    k_xy = 2.0 * ag * (120.0 * math.pi / 180.0)
    pll_scale = (2**40 / (2.0 * math.pi * fs)) / (2**22)

    await axil_write(dut, 0x00, 0x0020)  # soft_rst=1
    await axil_write(dut, 0x00, 0x001E)  # PLL/AGC/CLQ/FTR enabled
    # decim=256 (~3.9 kHz), lpf_shift=3 (fast wideband LPF ~24 us corr time), boxcar_log2=0 (OFF)
    await axil_write(dut, 0x04, (32 << 24) | (0 << 20) | (3 << 16) | 256)
    await axil_write(dut, 0x08, 16)
    await axil_write(dut, 0x0C, int(round((f0 / fs) * (2**32))))
    await axil_write(dut, 0x10, 1 << 22)
    await axil_write(dut, 0x14, 0)
    await axil_write(dut, 0x18, 0)
    await axil_write(dut, 0x1C, to_s24(800.0 * pll_scale, 14))
    await axil_write(dut, 0x20, to_s24(200_000.0 * dt * pll_scale, 14))
    await axil_write(dut, 0x24, to_s24(160.0, 14))
    await axil_write(dut, 0x28, to_s24(5_000.0 * dt, 14))
    await axil_write(dut, 0x2C, to_s24(240.0, 14))
    await axil_write(dut, 0x30, to_s24(12_000.0 * dt, 14))
    await axil_write(dut, 0x34, to_s24(240.0, 14))
    await axil_write(dut, 0x38, to_s24(12_000.0 * dt, 14))
    for addr_lo, val in [
        (0x54, math.cos(w0 * dt)), (0x5C, math.sin(w0 * dt)),
        (0x64, math.cos(w0 * dt)), (0x6C, math.sin(w0 * dt)),
    ]:
        lo, hi = to_s36(val, 34)
        await axil_write(dut, addr_lo, lo)
        await axil_write(dut, addr_lo + 4, hi)
    for addr_lo, val in [
        (0x74, 0.5 * (w0 / 100_000.0) * dt),
        (0x7C, 0.5 * (w0 / 95_000.0) * dt),
        (0x84, 0.5 * k_xy * dt),
        (0x8C, 0.0),
        (0x94, 0.0),  # 0 dps so FTR settles cleanly around 0 while DX=1.0 verifies unity DC gain
    ]:
        lo, hi = to_s36(val, 42)
        await axil_write(dut, addr_lo, lo)
        await axil_write(dut, addr_lo + 4, hi)
    lo_dt, hi_dt = to_s36(0.5 * dt, 36)
    await axil_write(dut, 0x9C, lo_dt)
    await axil_write(dut, 0xA0, hi_dt)
    # Inject strong wideband ADC noise so pre-decimation averaging reduction is unambiguous
    await axil_write(dut, 0xA4, (4000 << 16) | 0)
    await axil_write(dut, 0xA8, 0xCAFE_BEEF)
    await axil_write(dut, 0xAC, 0)
    await axil_write(dut, 0x44, 0)
    await axil_write(dut, 0x48, 0)
    await axil_write(dut, 0x4C, 0)
    await axil_write(dut, 0x50, 0x1000)
    await axil_write(dut, 0x40, int(round((w0 / 100_000.0) * (1 << 22))) & 0xFFFFFFFF)
    await axil_write(dut, 0x00, 0x00DE)
    await axil_write(dut, 0x00, 0x041F)  # run=1, CTRL[10]=1

    async def cap(n_fr: int) -> list[list[int]]:
        out, cur = [], []
        while len(out) < n_fr:
            await RisingEdge(dut.aclk)
            if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
                cur.append(from_s32(int(dut.m_axis_tdata.value)))
                if len(cur) == 8:
                    out.append(cur)
                    cur = []
        return out

    # Settle 16 frames (~4 ms), then capture 24 frames with boxcar_log2=0 (point-sampled)
    _ = await cap(16)
    fr_off = await cap(24)
    dx_off = [fr[0] / float(1 << 22) for fr in fr_off]
    ftr_off = [fr[7] / float(1 << 22) for fr in fr_off]
    sx_off = [fr[2] / float(1 << 22) for fr in fr_off]
    m_sx_off = sum(sx_off) / len(sx_off)
    std_sx_off = math.sqrt(sum((v - m_sx_off) ** 2 for v in sx_off) / len(sx_off))
    mean_dx_off = sum(dx_off) / len(dx_off)
    mean_ftr_off = sum(ftr_off) / len(ftr_off)

    # Enable boxcar_log2=8 (2^8 = 256-tick 100%-duty CIC-1 pre-decimation boxcar!)
    await axil_write(dut, 0x04, (32 << 24) | (8 << 20) | (3 << 16) | 256)
    _ = await cap(2)
    fr_on = await cap(24)
    dx_on = [fr[0] / float(1 << 22) for fr in fr_on]
    ftr_on = [fr[7] / float(1 << 22) for fr in fr_on]
    sx_on = [fr[2] / float(1 << 22) for fr in fr_on]
    m_sx_on = sum(sx_on) / len(sx_on)
    std_sx_on = math.sqrt(sum((v - m_sx_on) ** 2 for v in sx_on) / len(sx_on))
    mean_dx_on = sum(dx_on) / len(dx_on)
    mean_ftr_on = sum(ftr_on) / len(ftr_on)

    # Compare boxcar DC mean directly against adjacent point-sampled fallback window (eliminates AGC startup drift)
    await axil_write(dut, 0x04, (32 << 24) | (10 << 20) | (3 << 16) | 256)
    fr_fb = await cap(8)
    dx_fb = sum(fr[0] for fr in fr_fb) / (len(fr_fb) * float(1 << 22))
    dx_ro_now = from_s32(await axil_read(dut, 0xC0)) / float(1 << 22)

    red = std_sx_off / max(std_sx_on, 1e-12)
    cocotb.log.info(
        f"Pre-Decim Boxcar (N=256/256): std(SX) {std_sx_off:.3e} -> {std_sx_on:.3e} ({red:.2f}x noise cut) | "
        f"DX boxcar={mean_dx_on:.5f} vs fallback={dx_fb:.5f} vs DX_RO={dx_ro_now:.5f}"
    )
    assert red > 2.5, f"Expected >2.5x wideband noise std reduction with N=256 boxcar, got {red:.2f}x"
    assert abs(mean_dx_on - dx_fb) < 0.015, f"Boxcar broke unity DC gain on DX: boxcar={mean_dx_on} vs fallback={dx_fb}"
    assert abs(dx_fb - dx_ro_now) < 0.025, f"Safe fallback failed when 2^K > decim_div: {dx_fb} vs DX_RO={dx_ro_now}"


@cocotb.test()
async def tb_stage1_pl_int8_tcn_bit_exact(dut):
    """Bit-exact 0-LSB verification of on-chip PL INT8 Causal TCN (mems_tcn_hyst_int8) across 70 thermal steps."""
    import json
    from cocotb.triggers import ClockCycles

    cocotb.start_soon(Clock(dut.aclk, 5, units="ns").start())
    dut.aresetn.value = 0
    dut.s_axi_awvalid.value = 0
    dut.s_axi_wvalid.value = 0
    dut.s_axi_bready.value = 0
    dut.s_axi_arvalid.value = 0
    dut.s_axi_rready.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tdata.value = 0
    dut.s_axis_tlast.value = 0
    dut.m_axis_tready.value = 1
    await ClockCycles(dut.aclk, 6)
    dut.aresetn.value = 1
    await ClockCycles(dut.aclk, 4)

    # Confirm 0xF4 TCN_STATUS[15:8] advertises 0xA5 (HAS_PL_INT8_TCN)
    tcn_sig = await axil_read(dut, 0xF4)
    assert ((tcn_sig >> 8) & 0xFF) == 0xA5, f"Expected 0xF4[15:8]=0xA5 (HAS_PL_INT8_TCN), got 0x{tcn_sig:08X}"

    vec_path = Path(__file__).resolve().parent / "pl_tcn_int8_vectors.json"
    vecs = json.loads(vec_path.read_text(encoding="utf-8"))
    dT_seq = vecs["dT_cycle_q8"]
    exp_mdph = vecs["expected_mdph"]

    # Reset TCN ring buffers via CTRL[18], enable temp override CTRL[16]=1 + PL TCN CTRL[15]=1 (core run=0)
    await axil_write(dut, 0x00, (1 << 18) | (1 << 16) | (1 << 15))
    await ClockCycles(dut.aclk, 4)

    max_diff = 0
    for idx, (dT_q8, exp_v) in enumerate(zip(dT_seq, exp_mdph)):
        # Write signed Q8.8 delta-T into 0xBC[31:16], keep lower 16 bits zero
        await axil_write(dut, 0xBC, ((int(dT_q8) & 0xFFFF) << 16))
        # Pulse CTRL[17] (manual single-step inference) with CTRL[16]=1 & CTRL[15]=1
        await axil_write(dut, 0x00, (1 << 17) | (1 << 16) | (1 << 15))
        # Wait for 3-stage registered 440-MAC FSM completion (~1345 cycles)
        for _ in range(80):
            await ClockCycles(dut.aclk, 25)
            tcn_st = await axil_read(dut, 0xF4)
            if (tcn_st & 0x4) == 0 and (tcn_st & 0x2) != 0:
                break
        got_v = from_s32(await axil_read(dut, 0xF0))
        got_raw = from_s32(await axil_read(dut, 0xFC))
        assert got_v == got_raw, f"Step {idx}: gated {got_v} != raw {got_raw} while CTRL[15]=1"
        diff = abs(got_v - int(exp_v))
        max_diff = max(max_diff, diff)
        assert diff == 0, f"Step {idx}: RTL={got_v} mdph != Python golden={exp_v} mdph (dT_q8={dT_q8})"

    # Verify CTRL[15]=0 cleanly gates 0xF0 to 0 while keeping raw prediction readable at 0xFC
    await axil_write(dut, 0x00, (1 << 16))
    await ClockCycles(dut.aclk, 2)
    gated_off = from_s32(await axil_read(dut, 0xF0))
    raw_still = from_s32(await axil_read(dut, 0xFC))
    assert gated_off == 0, f"Expected 0xF0 == 0 when CTRL[15]=0, got {gated_off}"
    assert raw_still == int(exp_mdph[-1]), f"Expected 0xFC == {exp_mdph[-1]}, got {raw_still}"
    tcn_st_end = await axil_read(dut, 0xF4)
    step_cnt = (tcn_st_end >> 16) & 0xFFFF
    assert step_cnt == len(dT_seq), f"Expected step_cnt={len(dT_seq)}, got {step_cnt}"
    cocotb.log.info(
        f"PL INT8 Causal TCN BIT-EXACT PASS: {len(dT_seq)} steps, max_diff={max_diff} LSB (0 LSB!), "
        f"CTRL[15] gating verified, 25->55->25 C cancel={vecs['cycle_cancellation_pct']:.2f}%"
    )


@cocotb.test()
async def tb_stage1_tier2_ftrt_overlap_and_notch(dut):
    """Verify Tier 2 II=22 overlapped pipeline 0-LSB parity vs II=60, dynamic 250 kHz 2*f0 notch, and 20-bit RRW."""
    from cocotb.triggers import ClockCycles

    cocotb.start_soon(Clock(dut.aclk, 4, units="ns").start())  # 250 MHz clock!
    dut.aresetn.value = 0
    dut.s_axi_awvalid.value = 0
    dut.s_axi_wvalid.value = 0
    dut.s_axi_bready.value = 0
    dut.s_axi_arvalid.value = 0
    dut.s_axi_rready.value = 0
    dut.s_axis_tdata.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.m_axis_tready.value = 1
    await ClockCycles(dut.aclk, 6)
    dut.aresetn.value = 1
    await ClockCycles(dut.aclk, 4)

    # 1. Verify Tier 3 capability nibble in 0xF4[7:4] == 3 (>= 2 backward-compatible) and 0xF4[15:8] == 0xA5
    tcn_st = await axil_read(dut, 0xF4)
    assert ((tcn_st >> 8) & 0xFF) == 0xA5, f"Missing 0xA5 signature: 0x{tcn_st:08X}"
    assert ((tcn_st >> 4) & 0xF) == 3, f"Expected Tier 3 nibble 3 in 0xF4[7:4], got 0x{tcn_st:08X}"

    fs = 250_000.0
    dt = 1.0 / fs
    f0 = 11_000.0
    w0 = 2.0 * math.pi * f0
    ag = 0.40
    k_xy = 2.0 * ag * (120.0 * math.pi / 180.0)
    pll_scale = (2**40 / (2.0 * math.pi * fs)) / (2**22)

    async def run_at_div(tick_div: int, notch_en: bool, d1: int = 0, d2: int = 0, rrw: int = 0, n_frames: int = 8):
        await axil_write(dut, 0x00, 0x6020)  # soft_rst=1, broadcast
        await axil_write(dut, 0x00, 0x601E)  # soft_rst=0, broadcast
        await axil_write(dut, 0x04, (tick_div << 24) | (6 << 16) | 100)  # decim=100 (2.5 kHz @ 250 kHz)
        await axil_write(dut, 0x08, n_frames)
        await axil_write(dut, 0x0C, int(round((f0 / fs) * (2**32))))
        await axil_write(dut, 0x10, 1 << 22)
        await axil_write(dut, 0x14, 0)
        await axil_write(dut, 0x18, 0)
        await axil_write(dut, 0x1C, to_s24(800.0 * pll_scale, 14))
        await axil_write(dut, 0x20, to_s24(200_000.0 * dt * pll_scale, 14))
        await axil_write(dut, 0x24, to_s24(160.0, 14))
        await axil_write(dut, 0x28, to_s24(5_000.0 * dt, 14))
        await axil_write(dut, 0x2C, to_s24(240.0, 14))
        await axil_write(dut, 0x30, to_s24(12_000.0 * dt, 14))
        await axil_write(dut, 0x34, to_s24(240.0, 14))
        await axil_write(dut, 0x38, to_s24(12_000.0 * dt, 14))
        for addr_lo, val in [
            (0x54, math.cos(w0 * dt)), (0x5C, math.sin(w0 * dt)),
            (0x64, math.cos(2.0 * math.pi * (f0 + 0.5) * dt)), (0x6C, math.sin(2.0 * math.pi * (f0 + 0.5) * dt)),
        ]:
            lo, hi = to_s36(val, 34)
            await axil_write(dut, addr_lo, lo)
            await axil_write(dut, addr_lo + 4, hi)
        for addr_lo, val in [
            (0x74, 0.5 * (w0 / 100_000.0) * dt),
            (0x7C, 0.5 * (w0 / 95_000.0) * dt),
            (0x84, 0.5 * k_xy * dt),
            (0x8C, 0.0),
            (0x94, 0.5 * (2.0 * ag * (100.0 * math.pi / 180.0)) * dt),
        ]:
            lo, hi = to_s36(val, 42)
            await axil_write(dut, addr_lo, lo)
            await axil_write(dut, addr_lo + 4, hi)
        lo_dt, hi_dt = to_s36(0.5 * dt, 36)
        await axil_write(dut, 0x9C, lo_dt)
        await axil_write(dut, 0xA0, hi_dt)
        await axil_write(dut, 0xA4, (200 << 16) | 400)  # Noise ON to verify PRNG bit-exactness too!
        await axil_write(dut, 0xA8, 0xA5A51337)
        await axil_write(dut, 0xAC, ((d2 & 0x1F) << 25) | ((d1 & 0x1F) << 20) | (rrw & 0xFFFFF))
        await axil_write(dut, 0xB0, 0)
        await axil_write(dut, 0xB4, 0)
        await axil_write(dut, 0xB8, 0)
        await axil_write(dut, 0xBC, 0)
        await axil_write(dut, 0x44, 0)
        await axil_write(dut, 0x48, 0)
        await axil_write(dut, 0x4C, 0)
        await axil_write(dut, 0x50, 0x1000)
        await axil_write(dut, 0x40, int(round((w0 / 100_000.0) * (1 << 22))) & 0xFFFFFFFF)
        await axil_write(dut, 0x00, 0x60DE)  # state_load + pi_load
        ctrl = (2 << 19) | (0x0400 if notch_en else 0) | 0x001F  # fs_shift=2 (250 kHz)
        t0 = cocotb.utils.get_sim_time(units="ns")
        await axil_write(dut, 0x00, ctrl)
        words = []
        while len(words) < n_frames * 8:
            await RisingEdge(dut.aclk)
            if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
                words.append(from_s32(int(dut.m_axis_tdata.value)))
        elapsed_ns = cocotb.utils.get_sim_time(units="ns") - t0
        return words, elapsed_ns

    # 2. Bit-exact 0-LSB parity: Tier 3 II=14 and Tier 2 II=22 overlapped pipelines vs II=60 non-overlapped
    w_slow, t_slow = await run_at_div(60, notch_en=False, rrw=112000, n_frames=10)
    w_t2, t_t2 = await run_at_div(22, notch_en=False, rrw=112000, n_frames=10)
    w_t3, t_t3 = await run_at_div(14, notch_en=False, rrw=112000, n_frames=10)
    max_diff_22 = max(abs(a - b) for a, b in zip(w_slow, w_t2))
    max_diff_14 = max(abs(a - b) for a, b in zip(w_slow, w_t3))
    speedup_22 = t_slow / max(t_t2, 1.0)
    speedup_14 = t_slow / max(t_t3, 1.0)
    cocotb.log.info(
        f"Tier 3 II=14 & Tier 2 II=22 vs II=60 parity (1000 ticks + PRNG + 20-bit RRW=112000): "
        f"max_diff_22={max_diff_22} LSB, max_diff_14={max_diff_14} LSB | "
        f"elapsed {t_slow/1e3:.1f} us -> {t_t2/1e3:.1f} us ({speedup_22:.2f}x) -> {t_t3/1e3:.1f} us ({speedup_14:.2f}x)"
    )
    assert max_diff_22 == 0, f"II=22 overlapped pipeline diverged from II=60 by {max_diff_22} LSB!"
    assert max_diff_14 == 0, f"Tier 3 II=14 split-IIR pipeline diverged from II=60 by {max_diff_14} LSB!"
    assert speedup_22 > 2.5, f"Expected >2.5x speedup from II=60 -> II=22, got {speedup_22:.2f}x"
    assert speedup_14 > 3.8, f"Expected >3.8x speedup from II=60 -> II=14, got {speedup_14:.2f}x"

    # 2b. Verify 1-stage AXI4-Stream forward skid register at II=14 under aggressive m_axis_tready backpressure
    await axil_write(dut, 0x00, 0x6020)
    await axil_write(dut, 0x00, 0x601E)
    await axil_write(dut, 0x04, (14 << 24) | (6 << 16) | 100)
    await axil_write(dut, 0x08, 5)  # TLAST every 5 frames (40 words)
    await axil_write(dut, 0x00, 0x60DE)
    await axil_write(dut, 0x00, (2 << 19) | 0x001F)
    w_bp, tl_bp = [], []
    cyc_bp = 0
    while len(w_bp) < 80:
        # Toggle m_axis_tready deterministically (stalling 2 out of every 3 clocks)
        dut.m_axis_tready.value = 1 if (cyc_bp % 3 == 0) else 0
        await RisingEdge(dut.aclk)
        cyc_bp += 1
        if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
            w_bp.append(from_s32(int(dut.m_axis_tdata.value)))
            tl_bp.append(int(dut.m_axis_tlast.value))
    dut.m_axis_tready.value = 1
    assert w_bp == w_t3, "AXI4-Stream backpressure corrupted II=14 telemetry words!"
    assert [i for i, v in enumerate(tl_bp) if v == 1] == [39, 79], f"Backpressure TLAST mismatch: {tl_bp}"

    # 3. Verify dynamic SRLC32E 2*f0 notch at fs=250 kHz (d1=5, d2=4 -> z^-6, z^-5 nulls 22 kHz!)
    # Use lpf_shift=4 & decim=250 (1 kHz osr=1) with zero noise so 22 kHz ripple is clean and strong
    await axil_write(dut, 0x00, 0x6020)
    await axil_write(dut, 0x00, 0x601E)
    await axil_write(dut, 0x04, (22 << 24) | (4 << 16) | 250)
    await axil_write(dut, 0xA4, 0)
    await axil_write(dut, 0xAC, (4 << 25) | (5 << 20))  # dynamic SRLC32E taps d1=5, d2=4 for 250 kHz
    await axil_write(dut, 0x94, 0)
    await axil_write(dut, 0x98, 0)
    await axil_write(dut, 0x00, 0x60DE)
    await axil_write(dut, 0x00, (2 << 19) | 0x001F)  # notch OFF first

    async def cap8(n_fr: int):
        out, cur = [], []
        while len(out) < n_fr:
            await RisingEdge(dut.aclk)
            if dut.m_axis_tvalid.value and dut.m_axis_tready.value:
                cur.append(from_s32(int(dut.m_axis_tdata.value)))
                if len(cur) == 8:
                    out.append(cur)
                    cur = []
        return out

    _ = await cap8(8)
    f_raw = await cap8(6)
    dy_raw = sum(abs(fr[1]) for fr in f_raw) / (len(f_raw) * float(1 << 22))
    await axil_write(dut, 0x00, (2 << 19) | 0x041F)  # notch ON with dynamic d1=5, d2=4
    _ = await cap8(1)
    f_nt = await cap8(6)
    dy_nt = sum(abs(fr[1]) for fr in f_nt) / (len(f_nt) * float(1 << 22))
    rej_db = 20.0 * math.log10(max(dy_raw / max(dy_nt, 1e-12), 1.0))
    cocotb.log.info(f"Dynamic SRLC32E 2*f0 notch @ 250 kHz (d1=5, d2=4): dy {dy_raw:.3e} -> {dy_nt:.3e} ({rej_db:.1f} dB)")
    assert rej_db > 25.0, f"Expected >25 dB 2*f0 rejection @ 250 kHz with d1=5,d2=4, got {rej_db:.1f} dB"


def test_runner():
    root = Path(__file__).resolve().parents[1]
    runner = get_runner("verilator")
    runner.build(
        verilog_sources=[
            root / "rtl" / "common" / "sv_axil_slave_if.sv",
            root / "rtl" / "common" / "sv_nco_cordic.sv",
            root / "rtl" / "common" / "sv_lockin.sv",
            root / "rtl" / "common" / "sv_pi_ctrl.sv",
            root / "rtl" / "mems_hil" / "mems_plant_2dof.sv",
            root / "rtl" / "mems_hil" / "mems_ctrl_top.sv",
            root / "rtl" / "mems_hil" / "mems_hil_top.sv",
            root / "rtl" / "mems_hil" / "mems_tcn_hyst_int8.sv",
            root / "rtl" / "mems_hil" / "mems_hil_axis_wrap.sv",
        ],
        hdl_toplevel="mems_hil_axis_wrap",
        parameters={"TICK_DIV": 60},
        build_dir=root / "sim" / "sim_build" / "stage1_axis",
        build_args=["--sv", "-Wall"],
        always=True,
    )
    runner.test(
        hdl_toplevel="mems_hil_axis_wrap",
        test_module="test_stage1_axis",
        extra_env={"PYTHONPATH": str(root / "sim")},
    )
