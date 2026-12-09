"""cocotb + Verilator testbench for Stage 4 sonar_channel_hil.sv
(integer TDL, 4-tap Catmull-Rom Farrow fractional delay, and sv_nco_cordic Doppler)."""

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


def eval_farrow_py(s0: int, s1: int, s2: int, s3: int, mu_u16: int) -> int:
    if mu_u16 == 0:
        return s1
    c0 = s1 << 1
    c1 = s2 - s0
    c2 = (s0 << 1) - 5 * s1 + (s2 << 2) - s3
    c3 = -s0 + 3 * s1 - 3 * s2 + s3
    h1 = ((c3 * mu_u16 + 32768) >> 16) + c2
    h2 = ((h1 * mu_u16 + 32768) >> 16) + c1
    h3 = ((h2 * mu_u16 + 32768) >> 16) + c0
    h3 = (h3 + 1) >> 1
    return max(-32768, min(32767, h3))


def golden_tdl_farrow_q15(
    tx_i: np.ndarray,
    tx_q: np.ndarray,
    rays_cfg: list[tuple[int, int, int, int, int, int, int]],
    depth: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact Python reference matching sonar_channel_hil.sv (when doppler_word==0)."""
    buf_i = np.zeros(depth, dtype=np.int64)
    buf_q = np.zeros(depth, dtype=np.int64)
    wr = 0
    n = len(tx_i)
    out_i = np.zeros(n, dtype=np.int64)
    out_q = np.zeros(n, dtype=np.int64)
    pos = [(d_int << 16) | (d_frac & 0xFFFF) for (d_int, d_frac, *_rest) in rays_cfg]

    for k in range(n):
        buf_i[wr] = int(tx_i[k])
        buf_q[wr] = int(tx_q[k])
        acc_re = 0
        acc_im = 0
        for r_idx, (_, _, d_step, g_re, g_im, _dw, en) in enumerate(rays_cfg):
            if not en:
                continue
            d_int = (pos[r_idx] >> 16) & (depth - 1)
            mu = pos[r_idx] & 0xFFFF
            p0 = (wr - d_int + 1) & (depth - 1)
            p1 = (wr - d_int) & (depth - 1)
            p2 = (wr - d_int - 1) & (depth - 1)
            p3 = (wr - d_int - 2) & (depth - 1)
            sr = eval_farrow_py(int(buf_i[p0]), int(buf_i[p1]), int(buf_i[p2]), int(buf_i[p3]), mu)
            si = eval_farrow_py(int(buf_q[p0]), int(buf_q[p1]), int(buf_q[p2]), int(buf_q[p3]), mu)
            acc_re += sr * g_re - si * g_im
            acc_im += sr * g_im + si * g_re
            pos[r_idx] = (pos[r_idx] + d_step) & ((depth << 16) - 1)
        out_i[k] = round_sat_q15_py(acc_re)
        out_q[k] = round_sat_q15_py(acc_im)
        wr = (wr + 1) & (depth - 1)

    return out_i, out_q


async def configure_rays(dut, rays_cfg: list[tuple[int, int, int, int, int, int, int]]) -> None:
    for idx, (d_int, d_frac, d_step, g_re, g_im, dopp_word, en) in enumerate(rays_cfg):
        dut.cfg_wr_en.value = 1
        dut.cfg_ray_idx.value = idx
        dut.cfg_delay_int.value = d_int
        dut.cfg_delay_frac.value = d_frac & 0xFFFF
        dut.cfg_delay_step.value = d_step & 0xFFFF
        dut.cfg_gain_re.value = g_re & 0xFFFF
        dut.cfg_gain_im.value = g_im & 0xFFFF
        dut.cfg_doppler_word.value = dopp_word & 0xFFFFFFFF
        dut.cfg_ray_en.value = en
        await RisingEdge(dut.clk)
    dut.cfg_wr_en.value = 0
    await RisingEdge(dut.clk)


async def stream_samples(dut, tx_i: np.ndarray, tx_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(tx_i)
    rx_i = np.zeros(n, dtype=np.int64)
    rx_q = np.zeros(n, dtype=np.int64)
    dut.m_axis_tready.value = 1
    for k in range(n):
        dut.s_axis_tdata.value = pack_iq_q15(int(tx_i[k]), int(tx_q[k]))
        dut.s_axis_tlast.value = 1 if k == n - 1 else 0
        dut.s_axis_tvalid.value = 1
        while True:
            await RisingEdge(dut.clk)
            if int(dut.s_axis_tready.value) == 1:
                break
        dut.s_axis_tvalid.value = 0
        while True:
            await RisingEdge(dut.clk)
            if int(dut.m_axis_tvalid.value) == 1:
                rx_i[k], rx_q[k] = unpack_iq_q15(int(dut.m_axis_tdata.value))
                break
    return rx_i, rx_q


@cocotb.test()
async def tb_farrow_and_doppler_hil(dut):
    """Verify 0-LSB Farrow fractional-delay TDL and sv_nco_cordic Doppler rotation."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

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

    # --- Test 1: Multi-ray Farrow fractional-delay + wideband delay drift (0-LSB exact) ---
    env = make_environments()["shallow_littoral"]
    eigenrays, _ = solve_eigenrays(env, max_bounces=4)
    rays_cfg = []
    for idx in range(8):
        if idx < 4:
            r = eigenrays[idx]
            d_tot = r.excess_delay_ms * 2.0 + (0.37 if idx > 0 else 0.0)
            d_int = max(2, int(d_tot)) if idx > 0 else 0
            d_frac = int(round((d_tot - int(d_tot)) * 65536.0)) if idx > 0 else 0
            d_step = -128 if idx == 1 else 0  # live wideband time-scaling drift on surface bounce
            g_re = int(np.clip(round(0.45 * r.gain_linear * 32768.0), -32768, 32767))
            rays_cfg.append((d_int, d_frac, d_step, g_re, 0, 0, 1))
        else:
            rays_cfg.append((0, 0, 0, 0, 0, 0, 0))

    await configure_rays(dut, rays_cfg)

    n = 160
    t = np.arange(n, dtype=np.float64)
    tx_i = np.round(14000.0 * np.cos(2.0 * np.pi * 0.06 * t)).astype(np.int64)
    tx_q = np.round(14000.0 * np.sin(2.0 * np.pi * 0.06 * t)).astype(np.int64)

    ref_i, ref_q = golden_tdl_farrow_q15(tx_i, tx_q, rays_cfg)
    rtl_i, rtl_q = await stream_samples(dut, tx_i, tx_q)
    err_i = int(np.max(np.abs(rtl_i - ref_i)))
    err_q = int(np.max(np.abs(rtl_q - ref_q)))
    cocotb.log.info(f"Farrow + wideband drift max LSB error: I={err_i}, Q={err_q}")
    assert err_i == 0 and err_q == 0

    # --- Test 2: Single-ray sv_nco_cordic Doppler frequency shift check ---
    dut.rst_n.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    # Shift DC input by exact bin k = 7 out of N = 128 via sv_nco_cordic
    n_dopp = 128
    bin_k = 7
    dopp_word = round((bin_k / n_dopp) * (2**32))
    dopp_cfg = [(0, 0, 0, 32767, 0, dopp_word, 1)] + [(0, 0, 0, 0, 0, 0, 0)] * 7
    await configure_rays(dut, dopp_cfg)

    dc_i = np.full(n_dopp, 20000, dtype=np.int64)
    dc_q = np.zeros(n_dopp, dtype=np.int64)
    out_i, out_q = await stream_samples(dut, dc_i, dc_q)
    spec = np.abs(np.fft.fft(out_i + 1j * out_q))
    peak_bin = int(np.argmax(spec))
    cocotb.log.info(f"sv_nco_cordic Doppler rotator peak bin = {peak_bin} (expected {bin_k})")
    assert peak_bin == bin_k


def test_sonar_channel_hil_runner():
    runner = get_runner("verilator")
    build_dir = Path(__file__).resolve().parent / "build_sonar_channel_hil"
    runner.build(
        sources=[
            REPO_ROOT / "rtl" / "common" / "sv_nco_cordic.sv",
            REPO_ROOT / "rtl" / "sonar_dsp" / "sonar_channel_hil.sv",
        ],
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
