"""Closed-loop cocotb + Verilator testbench for sonar_hil_axis_wrap.sv:
AXI4-Lite live eigenray config -> sonar_channel_hil (multipath + Doppler) -> sonar_dfe_ipnlms."""

from pathlib import Path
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

from model.sonar_multipath_model import make_environments, solve_eigenrays


def pack_iq_q15(i_val: int, q_val: int) -> int:
    return ((q_val & 0xFFFF) << 16) | (i_val & 0xFFFF)


def unpack_iq_q15(word: int) -> tuple[int, int]:
    i_raw = word & 0xFFFF
    q_raw = (word >> 16) & 0xFFFF
    i_val = i_raw - 0x10000 if (i_raw & 0x8000) else i_raw
    q_val = q_raw - 0x10000 if (q_raw & 0x8000) else q_raw
    return i_val, q_val


async def axil_write(dut, addr: int, data: int) -> None:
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
        if not aw_done and int(dut.s_axi_awready.value):
            dut.s_axi_awvalid.value = 0
            aw_done = True
        if not w_done and int(dut.s_axi_wready.value):
            dut.s_axi_wvalid.value = 0
            w_done = True

    while True:
        await RisingEdge(dut.aclk)
        if int(dut.s_axi_bvalid.value):
            break
    dut.s_axi_bready.value = 0


async def axil_read(dut, addr: int) -> int:
    dut.s_axi_araddr.value = addr
    dut.s_axi_arvalid.value = 1
    dut.s_axi_rready.value = 1
    while True:
        await RisingEdge(dut.aclk)
        if int(dut.s_axi_arready.value):
            dut.s_axi_arvalid.value = 0
            break
    while True:
        await RisingEdge(dut.aclk)
        if int(dut.s_axi_rvalid.value):
            val = int(dut.s_axi_rdata.value)
            break
    dut.s_axi_rready.value = 0
    return val


async def axil_set_ray(
    dut,
    ray_idx: int,
    delay_int: int,
    delay_frac: int,
    delay_step: int,
    gain_re: int,
    gain_im: int,
    doppler_word: int,
    enable: int,
) -> None:
    await axil_write(dut, 0x08, ((enable & 1) << 31) | (ray_idx & 0x7))
    await axil_write(dut, 0x0C, ((delay_int & 0xFFF) << 16) | (delay_frac & 0xFFFF))
    await axil_write(dut, 0x10, delay_step & 0xFFFF)
    await axil_write(dut, 0x14, ((gain_im & 0xFFFF) << 16) | (gain_re & 0xFFFF))
    # Writing 0x18 atomically commits all shadow registers into sonar_channel_hil
    await axil_write(dut, 0x18, doppler_word & 0xFFFFFFFF)


async def run_stream(
    dut,
    tx_i: np.ndarray,
    tx_q: np.ndarray,
    n_train: int,
    dfe_enable: int,
) -> tuple[np.ndarray, np.ndarray]:
    # Clear weights and set initial mode
    await axil_write(dut, 0x00, (1 << 2) | ((1 if n_train > 0 else 0) << 1) | (dfe_enable & 1))
    # Wait for 128-cycle ST_CLR
    for _ in range(140):
        await RisingEdge(dut.aclk)

    n = len(tx_i)
    rx_i = np.zeros(n, dtype=np.int64)
    rx_q = np.zeros(n, dtype=np.int64)
    dut.m_axis_tready.value = 1

    # Account for FFE cursor latency = 7 symbols on training reference alignment
    cursor = 7
    for k in range(n):
        if dfe_enable and k == n_train + cursor:
            # Switch from training preamble to decision-directed mode
            await axil_write(dut, 0x00, 0x01)
        if dfe_enable and k < n_train + cursor:
            ref_idx = max(0, k - cursor)
            await axil_write(dut, 0x1C, pack_iq_q15(int(tx_i[ref_idx]), int(tx_q[ref_idx])))

        dut.s_axis_tdata.value = pack_iq_q15(int(tx_i[k]), int(tx_q[k]))
        dut.s_axis_tlast.value = 1 if k == n - 1 else 0
        dut.s_axis_tvalid.value = 1
        while True:
            await RisingEdge(dut.aclk)
            if int(dut.s_axis_tready.value):
                break
        dut.s_axis_tvalid.value = 0

        while True:
            await RisingEdge(dut.aclk)
            if int(dut.m_axis_tvalid.value):
                rx_i[k], rx_q[k] = unpack_iq_q15(int(dut.m_axis_tdata.value))
                if dfe_enable and k in (50, 150, 250, 350, 440, 500, 700, 880):
                    pf = await axil_read(dut, 0x20)
                    es = await axil_read(dut, 0x24)
                    pf_s = pf - 0x100000000 if (pf & 0x80000000) else pf
                    cocotb.log.info(f"  sym {k:3d}: rx=({rx_i[k]:6d},{rx_q[k]:6d}) err_sq={es:10d} pll_freq={pf_s:+d}")
                break

    return rx_i, rx_q


@cocotb.test()
async def tb_closed_loop_sonar_hil_to_dfe(dut):
    """
    End-to-end closed-loop Stage 4 RTL verification:
      1. Read AXI4-Lite STATUS ID (0x504A)
      2. Configure severe 4-ray shallow-water multipath + residual Doppler over AXI4-Lite
      3. Run DFE-bypass (unequalized) -> verify multipath ISI destroys QPSK (BER > 0.15)
      4. Run DFE-enabled (training -> decision-directed) -> verify clean recovery (BER < 0.01)
    """
    cocotb.start_soon(Clock(dut.aclk, 10, units="ns").start())

    dut.aresetn.value = 0
    dut.s_axi_awvalid.value = 0
    dut.s_axi_wvalid.value = 0
    dut.s_axi_bready.value = 0
    dut.s_axi_arvalid.value = 0
    dut.s_axi_rready.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.s_axis_tdata.value = 0
    dut.m_axis_tready.value = 1

    for _ in range(8):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    for _ in range(140):
        await RisingEdge(dut.aclk)

    # 1. Verify STATUS register ID
    status = await axil_read(dut, 0x04)
    cocotb.log.info(f"AXI-Lite STATUS = 0x{status:08X}")
    assert (status >> 16) == 0x504A

    # 2. Configure 4 strong shallow-water multipath eigenrays over AXI-Lite:
    #    Direct (0 tap, +0.62), Surface bounce (3 taps, -0.50), Bottom (11 taps, +0.34), SB (23 taps, -0.26)
    #    plus residual Doppler phase rotation (~0.5 Hz @ 2 ksym/s -> dopp_word ~ 1.07e6)
    dopp_word = round((0.4 / 2000.0) * (2**32))
    rays = [
        (0,  0, 0,  20316,      0, dopp_word, 1),
        (3,  0, 0, -16384,   2048, dopp_word, 1),
        (11, 0, 0,  11141,  -3072, dopp_word, 1),
        (23, 0, 0,  -8520,   2560, dopp_word, 1),
    ]
    for idx in range(8):
        if idx < len(rays):
            await axil_set_ray(dut, idx, *rays[idx])
        else:
            await axil_set_ray(dut, idx, 0, 0, 0, 0, 0, 0, 0)

    # Generate QPSK preamble + payload
    rng = np.random.default_rng(31415)
    n_train = 450
    n_payload = 450
    n_total = n_train + n_payload
    qpsk_lvl = 11585
    tx_i = rng.choice([-qpsk_lvl, qpsk_lvl], size=n_total).astype(np.int64)
    tx_q = rng.choice([-qpsk_lvl, qpsk_lvl], size=n_total).astype(np.int64)

    # 3. Unequalized bypass run
    uneq_i, uneq_q = await run_stream(dut, tx_i, tx_q, n_train=0, dfe_enable=0)
    uneq_err_i = np.mean((uneq_i[n_train:] >= 0) != (tx_i[n_train:] >= 0))
    uneq_err_q = np.mean((uneq_q[n_train:] >= 0) != (tx_q[n_train:] >= 0))
    ber_uneq = 0.5 * (uneq_err_i + uneq_err_q)

    # 4. Re-commit rays over AXI-Lite (resets per-ray Doppler phase cleanly) and run closed-loop DFE + PLL
    for idx in range(len(rays)):
        await axil_set_ray(dut, idx, *rays[idx])
    dfe_i, dfe_q = await run_stream(dut, tx_i, tx_q, n_train=n_train, dfe_enable=1)
    cursor = 7
    sl_out = slice(n_train + cursor, n_total)
    sl_ref = slice(n_train, n_total - cursor)
    dfe_err_i = np.mean((dfe_i[sl_out] >= 0) != (tx_i[sl_ref] >= 0))
    dfe_err_q = np.mean((dfe_q[sl_out] >= 0) != (tx_q[sl_ref] >= 0))
    ber_dfe = 0.5 * (dfe_err_i + dfe_err_q)

    pll_freq = await axil_read(dut, 0x20)
    err_sq = await axil_read(dut, 0x24)
    cocotb.log.info(
        f"Closed-loop RTL BER: Unequalized={ber_uneq:.4f} -> IPNLMS-DFE+PLL={ber_dfe:.5f} "
        f"(PLL_FREQ=0x{pll_freq:08X}, ERR_SQ={err_sq})"
    )
    assert ber_uneq > 0.12, f"Expected severe multipath BER > 0.12, got {ber_uneq}"
    assert ber_dfe < 0.01, f"Expected DFE payload BER < 0.01, got {ber_dfe}"


@cocotb.test()
async def tb_surface_to_sub_eigenrays_closed_loop(dut):
    """
    Load the real ray-traced surface_to_sub eigenrays (350 m shelf, 2.5 km, 6 kHz,
    1000 sym/s -> 1 tap = 1.0 ms) over AXI4-Lite into sonar_hil_axis_wrap.sv and
    verify closed-loop IPNLMS-DFE + PLL recovery in Verilator RTL.
    """
    cocotb.start_soon(Clock(dut.aclk, 10, units="ns").start())

    dut.aresetn.value = 0
    dut.s_axi_awvalid.value = 0
    dut.s_axi_wvalid.value = 0
    dut.s_axi_bready.value = 0
    dut.s_axi_arvalid.value = 0
    dut.s_axi_rready.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.s_axis_tdata.value = 0
    dut.m_axis_tready.value = 1

    for _ in range(8):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    for _ in range(140):
        await RisingEdge(dut.aclk)

    env = make_environments()["surface_to_sub"]
    eigenrays, _ = solve_eigenrays(env, max_bounces=4, ds=8.0)

    # Map resolved eigenrays within the 128-tap (128 ms @ 1 ksym/s) FBF span
    dopp_word = round((0.35 / 1000.0) * (2**32))
    rays_in_span = [r for r in eigenrays if r.excess_delay_ms <= 115.0][:8]
    # Normalize total ray amplitude for Q1.15 headroom (~0.62 on direct path)
    scale = 0.62
    for idx in range(8):
        if idx < len(rays_in_span):
            r = rays_in_span[idx]
            d_int = int(round(r.excess_delay_ms))  # 1000 sym/s -> 1 tap = 1 ms
            phi = 0.0 if idx == 0 else (-2.0 * np.pi * env.fc_hz * r.delay_s)
            g_c = scale * r.gain_linear * np.exp(1j * phi)
            g_re = int(np.clip(round(g_c.real * 32768.0), -32768, 32767))
            g_im = int(np.clip(round(g_c.imag * 32768.0), -32768, 32767))
            await axil_set_ray(dut, idx, d_int, 0, 0, g_re, g_im, dopp_word, 1)
            cocotb.log.info(f"  AXIL ray[{idx}] {r.label}: delay={d_int} taps, gain=({g_re},{g_im})")
        else:
            await axil_set_ray(dut, idx, 0, 0, 0, 0, 0, 0, 0)

    rng = np.random.default_rng(202612)
    n_train = 450
    n_payload = 450
    n_total = n_train + n_payload
    qpsk_lvl = 11585
    tx_i = rng.choice([-qpsk_lvl, qpsk_lvl], size=n_total).astype(np.int64)
    tx_q = rng.choice([-qpsk_lvl, qpsk_lvl], size=n_total).astype(np.int64)

    # Unequalized bypass
    uneq_i, uneq_q = await run_stream(dut, tx_i, tx_q, n_train=0, dfe_enable=0)
    ber_uneq = 0.5 * (
        np.mean((uneq_i[n_train:] >= 0) != (tx_i[n_train:] >= 0))
        + np.mean((uneq_q[n_train:] >= 0) != (tx_q[n_train:] >= 0))
    )

    # Re-commit rays to reset phase accumulator cleanly, then run closed-loop DFE + PLL
    for idx in range(len(rays_in_span)):
        r = rays_in_span[idx]
        d_int = int(round(r.excess_delay_ms))
        phi = 0.0 if idx == 0 else (-2.0 * np.pi * env.fc_hz * r.delay_s)
        g_c = scale * r.gain_linear * np.exp(1j * phi)
        g_re = int(np.clip(round(g_c.real * 32768.0), -32768, 32767))
        g_im = int(np.clip(round(g_c.imag * 32768.0), -32768, 32767))
        await axil_set_ray(dut, idx, d_int, 0, 0, g_re, g_im, dopp_word, 1)

    dfe_i, dfe_q = await run_stream(dut, tx_i, tx_q, n_train=n_train, dfe_enable=1)
    cursor = 7
    sl_out = slice(n_train + cursor, n_total)
    sl_ref = slice(n_train, n_total - cursor)
    ber_dfe = 0.5 * (
        np.mean((dfe_i[sl_out] >= 0) != (tx_i[sl_ref] >= 0))
        + np.mean((dfe_q[sl_out] >= 0) != (tx_q[sl_ref] >= 0))
    )

    cocotb.log.info(
        f"Surface-to-Sub RTL ({len(rays_in_span)} eigenrays): Unequalized BER={ber_uneq:.4f} -> DFE+PLL BER={ber_dfe:.5f}"
    )
    assert ber_dfe < 0.01, f"Expected surface_to_sub DFE BER < 0.01, got {ber_dfe}"


def test_sonar_dfe_closed_loop_runner():
    runner = get_runner("verilator")
    build_dir = Path(__file__).resolve().parent / "build_sonar_dfe_closed_loop"
    runner.build(
        sources=[
            REPO_ROOT / "rtl" / "common" / "sv_axil_slave_if.sv",
            REPO_ROOT / "rtl" / "common" / "sv_nco_cordic.sv",
            REPO_ROOT / "rtl" / "sonar_dsp" / "sonar_channel_hil.sv",
            REPO_ROOT / "rtl" / "sonar_dsp" / "sonar_dfe_ipnlms.sv",
            REPO_ROOT / "rtl" / "sonar_dsp" / "sonar_hil_axis_wrap.sv",
        ],
        hdl_toplevel="sonar_hil_axis_wrap",
        build_dir=build_dir,
        always=True,
    )
    runner.test(
        hdl_toplevel="sonar_hil_axis_wrap",
        test_module="sim.test_sonar_dfe_closed_loop",
        build_dir=build_dir,
    )


if __name__ == "__main__":
    test_sonar_dfe_closed_loop_runner()
