"""cocotb + Verilator bit-exact testbench for Stage 4 sonar_channel_hil.sv."""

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


def round_sat_q15_py(val: int) -> int:
    shifted = (val + 16384) >> 15
    if shifted > 32767:
        return 32767
    if shifted < -32768:
        return -32768
    return shifted


def golden_tdl_q15(
    tx_i: np.ndarray,
    tx_q: np.ndarray,
    rays_cfg: list[tuple[int, int, int, int]],
    depth: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact Python reference matching sonar_channel_hil.sv."""
    buf_i = np.zeros(depth, dtype=np.int64)
    buf_q = np.zeros(depth, dtype=np.int64)
    wr = 0
    n = len(tx_i)
    out_i = np.zeros(n, dtype=np.int64)
    out_q = np.zeros(n, dtype=np.int64)

    for k in range(n):
        buf_i[wr] = int(tx_i[k])
        buf_q[wr] = int(tx_q[k])
        acc_re = 0
        acc_im = 0
        for delay, g_re, g_im, en in rays_cfg:
            if not en:
                continue
            rd = (wr - delay) & (depth - 1)
            sr = int(buf_i[rd])
            si = int(buf_q[rd])
            acc_re += sr * g_re - si * g_im
            acc_im += sr * g_im + si * g_re
        out_i[k] = round_sat_q15_py(acc_re)
        out_q[k] = round_sat_q15_py(acc_im)
        wr = (wr + 1) & (depth - 1)

    return out_i, out_q


async def configure_rays(dut, rays_cfg: list[tuple[int, int, int, int]]) -> None:
    for idx, (delay, g_re, g_im, en) in enumerate(rays_cfg):
        dut.cfg_wr_en.value = 1
        dut.cfg_ray_idx.value = idx
        dut.cfg_delay.value = delay
        dut.cfg_gain_re.value = g_re & 0xFFFF
        dut.cfg_gain_im.value = g_im & 0xFFFF
        dut.cfg_ray_en.value = en
        await RisingEdge(dut.clk)
    dut.cfg_wr_en.value = 0
    await RisingEdge(dut.clk)


async def stream_samples(
    dut,
    tx_i: np.ndarray,
    tx_q: np.ndarray,
    backpressure_every: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    n = len(tx_i)
    rx_i = np.zeros(n, dtype=np.int64)
    rx_q = np.zeros(n, dtype=np.int64)
    tlasts = []

    for k in range(n):
        # Drive input sample
        dut.s_axis_tdata.value = pack_iq_q15(int(tx_i[k]), int(tx_q[k]))
        dut.s_axis_tlast.value = 1 if k == n - 1 else 0
        dut.s_axis_tvalid.value = 1
        while True:
            await RisingEdge(dut.clk)
            if int(dut.s_axis_tready.value) == 1:
                break
        dut.s_axis_tvalid.value = 0

        # Optional AXI4-Stream backpressure test on output
        if backpressure_every and (k % backpressure_every == 0):
            dut.m_axis_tready.value = 0
            for _ in range(3):
                await RisingEdge(dut.clk)
        dut.m_axis_tready.value = 1

        while True:
            await RisingEdge(dut.clk)
            if int(dut.m_axis_tvalid.value) == 1 and int(dut.m_axis_tready.value) == 1:
                yi, yq = unpack_iq_q15(int(dut.m_axis_tdata.value))
                rx_i[k] = yi
                rx_q[k] = yq
                tlasts.append(int(dut.m_axis_tlast.value))
                break

    return rx_i, rx_q, tlasts


@cocotb.test()
async def tb_sonar_channel_hil_impulse_and_qpsk(dut):
    """
    1. Configure shallow_littoral eigenrays from model/sonar_multipath_model.py
    2. Verify exact 0-LSB impulse response & surface phase inversion (-1)
    3. Stream 512 QPSK baseband symbols with AXI4-Stream backpressure and
       assert 0-LSB bit-exact match against Python Q1.15 golden reference
    """
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())  # 100 MHz

    dut.rst_n.value = 0
    dut.cfg_wr_en.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.s_axis_tdata.value = 0
    dut.m_axis_tready.value = 1

    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # Pull physical eigenrays from Stage 4 golden model (symbol rate = 2 kHz -> 1 tap = 0.5 ms)
    env = make_environments()["shallow_littoral"]
    eigenrays, _ = solve_eigenrays(env, max_bounces=4)

    # Map top 8 eigenrays onto integer tap delays at 2 kHz symbol rate (scale gains by 0.5 for Q1.15 headroom)
    rays_cfg: list[tuple[int, int, int, int]] = []
    for idx in range(8):
        if idx < len(eigenrays):
            r = eigenrays[idx]
            d_tap = min(int(round(r.excess_delay_ms * 2.0)), 4095)
            # Include realistic deterministic carrier phase per bounce path
            phi = 0.0 if idx == 0 else (-2.0 * np.pi * env.fc_hz * r.delay_s)
            g_c = 0.5 * r.gain_linear * np.exp(1j * phi)
            g_re = int(np.clip(round(g_c.real * 32768.0), -32768, 32767))
            g_im = int(np.clip(round(g_c.imag * 32768.0), -32768, 32767))
            rays_cfg.append((d_tap, g_re, g_im, 1))
        else:
            rays_cfg.append((0, 0, 0, 0))

    await configure_rays(dut, rays_cfg)

    # --- Test 1: Impulse response ---
    n_imp = 128
    imp_i = np.zeros(n_imp, dtype=np.int64)
    imp_q = np.zeros(n_imp, dtype=np.int64)
    imp_i[0] = 16384  # +0.5 in Q1.15

    ref_imp_i, ref_imp_q = golden_tdl_q15(imp_i, imp_q, rays_cfg)
    rtl_imp_i, rtl_imp_q, imp_last = await stream_samples(dut, imp_i, imp_q)

    err_imp_i = int(np.max(np.abs(rtl_imp_i - ref_imp_i)))
    err_imp_q = int(np.max(np.abs(rtl_imp_q - ref_imp_q)))
    cocotb.log.info(f"Impulse max LSB error: I={err_imp_i}, Q={err_imp_q}")
    assert err_imp_i == 0 and err_imp_q == 0
    assert imp_last[-1] == 1 and sum(imp_last[:-1]) == 0

    # --- Test 2: Continuous QPSK payload stream with AXI-Stream backpressure ---
    # Reset DUT cleanly before stream test
    dut.rst_n.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    await configure_rays(dut, rays_cfg)

    rng = np.random.default_rng(2026)
    n_sym = 512
    qpsk_lvl = 11585  # ~0.5 / sqrt(2) in Q1.15
    tx_i = rng.choice([-qpsk_lvl, qpsk_lvl], size=n_sym).astype(np.int64)
    tx_q = rng.choice([-qpsk_lvl, qpsk_lvl], size=n_sym).astype(np.int64)

    ref_i, ref_q = golden_tdl_q15(tx_i, tx_q, rays_cfg)
    rtl_i, rtl_q, sym_last = await stream_samples(dut, tx_i, tx_q, backpressure_every=17)

    err_i = int(np.max(np.abs(rtl_i - ref_i)))
    err_q = int(np.max(np.abs(rtl_q - ref_q)))
    cocotb.log.info(f"QPSK 512-sym stream max LSB error (with backpressure): I={err_i}, Q={err_q}")
    assert err_i == 0 and err_q == 0
    assert sym_last[-1] == 1 and sum(sym_last[:-1]) == 0


def test_sonar_channel_hil_runner():
    runner = get_runner("verilator")
    build_dir = Path(__file__).resolve().parent / "build_sonar_channel_hil"
    runner.build(
        sources=[REPO_ROOT / "rtl" / "sonar_dsp" / "sonar_channel_hil.sv"],
        hdl_toplevel="sonar_channel_hil",
        build_dir=build_dir,
        always=True,
    )
    runner.test(
        hdl_toplevel="sonar_channel_hil",
        test_module="sim.test_sonar_channel_hil",
        build_dir=build_dir,
    )


if __name__ == "__main__":
    test_sonar_channel_hil_runner()
