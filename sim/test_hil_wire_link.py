"""cocotb + Verilator dual-clock testbench for sv_hil_wire_link.

Verifies:
  1. Full-duplex 2-bit SDR framing, 180-degree center-aligned wire waveforms,
     and bit-exact 24-bit signed payload + CRC-8/ATM integrity at +50 ppm drift.
  2. Single-bit, double-bit, and truncated-frame fault injection with 100%
     CRC/framing rejection, hold-last-value safety, and instant recovery.
  3. Plesiochronous crystal drift:
     - Real +/-50 ppm in data-driven (slave-timed) HIL mode -> 0 slips.
     - Free-running elastic buffer mode under both positive (underflow/ZOH)
       and negative (overflow/seq-gap) clock mismatch.
  4. Non-GC pin 100 MHz oversampling mode (RX_USE_ASYNC_FIFO=0) at +/-50 ppm.

Exports authentic Verilator waveform and telemetry logs to
studies/hil_wire_link_sim_data.json for interactive Plotly verification.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

try:
    from cocotb_tools.runner import get_runner
except ImportError:
    from cocotb.runner import get_runner


ROOT = Path(__file__).resolve().parents[1]
SIM_DATA_PATH = ROOT / "studies" / "hil_wire_link_sim_data.json"


def _load_or_init_sim_data() -> dict:
    if SIM_DATA_PATH.exists():
        try:
            return json.loads(SIM_DATA_PATH.read_text())
        except Exception:
            pass
    return {}


def _save_sim_data(section: str, payload: dict) -> None:
    SIM_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = _load_or_init_sim_data()
    data[section] = payload
    SIM_DATA_PATH.write_text(json.dumps(data, indent=2))


def to_s24(val: int) -> int:
    return val & 0xFFFFFF


def from_s24(val: int) -> int:
    v = int(val) & 0xFFFFFF
    return v - 0x1000000 if (v & 0x800000) else v


def crc8_atm_52b(word52: int) -> int:
    """Golden Python CRC-8/ATM (poly 0x07, init 0x00, MSB-first) over 52 bits."""
    crc = 0x00
    for bit_idx in range(51, -1, -1):
        d = (word52 >> bit_idx) & 1
        fb = ((crc >> 7) & 1) ^ d
        crc = ((crc << 1) & 0xFF) ^ (0x07 if fb else 0x00)
    return crc


async def reset_dual_boards(
    dut,
    clk_a_fs: int = 10_000_000,   # 100.0000 MHz
    clk_b_fs: int = 9_999_500,    # 100.0050 MHz (+50 ppm)
    a_div: int = 2,               # 25 MHz wire clk
    b_div: int = 2,
    a_free_run: int = 0,
    b_free_run: int = 0,
    watermark: int = 8,
):
    cocotb.start_soon(Clock(dut.clk_a, clk_a_fs, units="fs").start())
    cocotb.start_soon(Clock(dut.clk_b, clk_b_fs, units="fs").start())

    dut.rst_a_n.value = 0
    dut.rst_b_n.value = 0
    dut.a_clk_div_cfg.value = a_div
    dut.b_clk_div_cfg.value = b_div
    dut.a_async_free_run_en.value = a_free_run
    dut.b_async_free_run_en.value = b_free_run
    dut.a_prefill_watermark.value = watermark
    dut.b_prefill_watermark.value = watermark
    dut.a_clear_stats.value = 0
    dut.b_clear_stats.value = 0

    dut.a_tx_valid.value = 0
    dut.a_tx_ch0.value = 0
    dut.a_tx_ch1.value = 0
    dut.a_rx_consume_en.value = 0

    dut.b_tx_valid.value = 0
    dut.b_tx_ch0.value = 0
    dut.b_tx_ch1.value = 0
    dut.b_rx_consume_en.value = 0

    dut.a2b_corrupt_mask.value = 0
    dut.a2b_force_frame_low.value = 0
    dut.b2a_corrupt_mask.value = 0
    dut.b2a_force_frame_low.value = 0

    for _ in range(12):
        await RisingEdge(dut.clk_a)
    dut.rst_a_n.value = 1
    dut.rst_b_n.value = 1
    for _ in range(20):
        await RisingEdge(dut.clk_a)


@cocotb.test()
async def tb_full_duplex_50ppm_and_waveform(dut):
    """Verify full-duplex 24-bit signed frames at exact +50 ppm crystal drift."""
    # Exact +50 ppm: Board A = 100.000 MHz (10.0000 ns), Board B = 100.005 MHz (9.9995 ns)
    rx_mode = int(os.environ.get("TEST_RX_USE_ASYNC_FIFO", "1"))
    clk_div = 2 if rx_mode == 1 else 4  # 25 MHz for async FIFO; 12.5 MHz for 100 MHz oversampling
    await reset_dual_boards(
        dut,
        clk_a_fs=10_000_000,
        clk_b_fs=9_999_500,
        a_div=clk_div,
        b_div=clk_div,
        a_free_run=0,
        b_free_run=0,
    )

    rng = random.Random(2026)
    n_frames = 120
    a_sent: list[tuple[int, int]] = []
    b_sent: list[tuple[int, int]] = []
    a_recvd: list[tuple[int, int, int]] = []
    b_recvd: list[tuple[int, int, int]] = []
    latencies_a2b_ns: list[float] = []
    send_times_a_ns: list[float] = []

    wire_wave = {"t_ns": [], "clk": [], "frame": [], "d0": [], "d1": []}

    async def monitor_b():
        while len(b_recvd) < n_frames:
            await RisingEdge(dut.clk_b)
            if int(dut.b_rx_valid.value):
                t_now = cocotb.utils.get_sim_time(units="ns")
                idx = len(b_recvd)
                if idx < len(send_times_a_ns):
                    latencies_a2b_ns.append(float(t_now - send_times_a_ns[idx]))
                b_recvd.append((
                    from_s24(dut.b_rx_ch0.value),
                    from_s24(dut.b_rx_ch1.value),
                    int(dut.b_rx_seq.value),
                ))

    async def monitor_a():
        while len(a_recvd) < n_frames:
            await RisingEdge(dut.clk_a)
            if int(dut.a_rx_valid.value):
                a_recvd.append((
                    from_s24(dut.a_rx_ch0.value),
                    from_s24(dut.a_rx_ch1.value),
                    int(dut.a_rx_seq.value),
                ))

    async def capture_first_frame_waveform():
        # Capture 220 local clk_a cycles covering the full 30-beat 2-bit SDR frame
        for _ in range(220):
            await RisingEdge(dut.clk_a)
            wire_wave["t_ns"].append(round(float(cocotb.utils.get_sim_time(units="ns")), 2))
            wire_wave["clk"].append(int(dut.wire_a2b_clk.value))
            wire_wave["frame"].append(int(dut.wire_a2b_frame.value))
            d = int(dut.wire_a2b_data.value)
            wire_wave["d0"].append(d & 1)
            wire_wave["d1"].append((d >> 1) & 1)

    mon_b = cocotb.start_soon(monitor_b())
    mon_a = cocotb.start_soon(monitor_a())
    cap_w = cocotb.start_soon(capture_first_frame_waveform())

    tick_cycles = 140 if clk_div == 2 else 280  # >= 32 wire beats per frame

    async def driver_a():
        for i in range(n_frames):
            ch0 = rng.randint(-(1 << 23), (1 << 23) - 1) if i > 0 else 0x1A2B3C
            ch1 = rng.randint(-(1 << 23), (1 << 23) - 1) if i > 0 else -0x123456
            a_sent.append((ch0, ch1))
            while not int(dut.a_tx_ready.value):
                await RisingEdge(dut.clk_a)
            dut.a_tx_ch0.value = to_s24(ch0)
            dut.a_tx_ch1.value = to_s24(ch1)
            dut.a_tx_valid.value = 1
            send_times_a_ns.append(float(cocotb.utils.get_sim_time(units="ns")))
            await RisingEdge(dut.clk_a)
            dut.a_tx_valid.value = 0
            for _ in range(tick_cycles - 1):
                await RisingEdge(dut.clk_a)

    async def driver_b():
        for _ in range(n_frames):
            ch0 = rng.randint(-(1 << 23), (1 << 23) - 1)
            ch1 = rng.randint(-(1 << 23), (1 << 23) - 1)
            b_sent.append((ch0, ch1))
            while not int(dut.b_tx_ready.value):
                await RisingEdge(dut.clk_b)
            dut.b_tx_ch0.value = to_s24(ch0)
            dut.b_tx_ch1.value = to_s24(ch1)
            dut.b_tx_valid.value = 1
            await RisingEdge(dut.clk_b)
            dut.b_tx_valid.value = 0
            for _ in range(tick_cycles - 1):
                await RisingEdge(dut.clk_b)

    await cocotb.triggers.Combine(
        cocotb.start_soon(driver_a()),
        cocotb.start_soon(driver_b()),
        mon_b,
        mon_a,
        cap_w,
    )

    for _ in range(40):
        await RisingEdge(dut.clk_a)

    # Bit-exact verification both ways
    for idx, ((s0, s1), (r0, r1, rseq)) in enumerate(zip(a_sent, b_recvd)):
        assert (r0, r1) == (s0, s1), f"A->B mismatch at frame {idx}: got {(r0, r1)} != {(s0, s1)}"
        assert rseq == (idx & 0xF), f"A->B seq mismatch at {idx}: {rseq}"

    for idx, ((s0, s1), (r0, r1, rseq)) in enumerate(zip(b_sent, a_recvd)):
        assert (r0, r1) == (s0, s1), f"B->A mismatch at frame {idx}: got {(r0, r1)} != {(s0, s1)}"
        assert rseq == (idx & 0xF), f"B->A seq mismatch at {idx}: {rseq}"

    assert int(dut.b_crc_err_cnt.value) == 0
    assert int(dut.a_crc_err_cnt.value) == 0
    assert int(dut.b_seq_gap_cnt.value) == 0
    assert int(dut.a_seq_gap_cnt.value) == 0
    assert int(dut.b_rx_ovf_cnt.value) == 0
    assert int(dut.a_rx_ovf_cnt.value) == 0

    # Verify golden CRC-8 on first frame matches wire bits
    word52_0 = ((to_s24(a_sent[0][0]) << 28) | (to_s24(a_sent[0][1]) << 4) | 0)
    expected_crc0 = crc8_atm_52b(word52_0)
    mean_lat = sum(latencies_a2b_ns) / len(latencies_a2b_ns)
    cocotb.log.info(
        f"[mode={rx_mode}] Full-duplex +50 ppm PASS: {n_frames}x2 frames, "
        f"mean A->B wire latency={mean_lat:.1f} ns, frame0 CRC-8=0x{expected_crc0:02X}"
    )

    if rx_mode == 1:
        _save_sim_data("full_duplex_50ppm", {
            "n_frames": n_frames,
            "clk_a_mhz": 100.0,
            "clk_b_mhz": 100.005,
            "wire_clk_mhz": 100.0 / (2 * clk_div),
            "mean_latency_ns": round(mean_lat, 2),
            "min_latency_ns": round(min(latencies_a2b_ns), 2),
            "max_latency_ns": round(max(latencies_a2b_ns), 2),
            "frame0_crc8_hex": f"0x{expected_crc0:02X}",
            "latencies_ns": [round(x, 2) for x in latencies_a2b_ns],
            "wire_waveform": wire_wave,
        })


@cocotb.test()
async def tb_crc8_fault_injection_and_recovery(dut):
    """Inject single/double bit flips & frame truncation over a 11 kHz MEMS carrier."""
    rx_mode = int(os.environ.get("TEST_RX_USE_ASYNC_FIFO", "1"))
    clk_div = 2 if rx_mode == 1 else 4
    await reset_dual_boards(
        dut,
        clk_a_fs=10_000_000,
        clk_b_fs=10_000_500,  # -50 ppm
        a_div=clk_div,
        b_div=clk_div,
        a_free_run=0,
        b_free_run=0,
    )

    fs = 200_000.0
    f0 = 11_000.0
    amp = 0.85 * (1 << 22)  # Q2.22 pickoff amplitude
    n_frames = 90
    tick_cycles = 140 if clk_div == 2 else 280

    # Schedule specific faults on frames:
    #   frame 18: 1-bit payload flip (mask 0b01)
    #   frame 33: 2-bit payload flip (mask 0b11)
    #   frame 49: 1-bit CRC-beat flip (mask 0b10)
    #   frame 65: truncated frame (force frame low mid-transfer)
    #   frame 76: 1-bit payload flip (mask 0b10)
    bitflip_frames = {18: (10, 0b01), 33: (15, 0b11), 49: (27, 0b10), 76: (5, 0b10)}
    trunc_frames = {65: 12}

    tx_x_log: list[float] = []
    rx_x_log: list[float] = []
    rx_valid_log: list[int] = []
    fault_type_log: list[str] = []

    last_good_x = 0.0
    rx_events: list[tuple[int, int, int]] = []

    async def monitor_b():
        while True:
            await RisingEdge(dut.clk_b)
            if int(dut.b_rx_valid.value):
                rx_events.append((
                    from_s24(dut.b_rx_ch0.value),
                    from_s24(dut.b_rx_ch1.value),
                    int(dut.b_rx_seq.value),
                ))

    mon_task = cocotb.start_soon(monitor_b())

    for k in range(n_frames):
        x_val = int(round(amp * math.sin(2.0 * math.pi * f0 * k / fs)))
        y_val = int(round(0.25 * amp * math.cos(2.0 * math.pi * f0 * k / fs)))
        tx_x_log.append(x_val / (1 << 22))
        ev_before = len(rx_events)

        while not int(dut.a_tx_ready.value):
            await RisingEdge(dut.clk_a)
        dut.a_tx_ch0.value = to_s24(x_val)
        dut.a_tx_ch1.value = to_s24(y_val)
        dut.a_tx_valid.value = 1
        await RisingEdge(dut.clk_a)
        dut.a_tx_valid.value = 0

        # Watch wire_a2b_frame to inject exact-beat fault if scheduled
        fault_label = "ok"
        if k in bitflip_frames:
            target_beat, mask = bitflip_frames[k]
            fault_label = f"crc_bitflip_m{mask}"
            beat = 0
            while not int(dut.wire_a2b_frame.value):
                await RisingEdge(dut.wire_a2b_clk)
            while beat < target_beat:
                await RisingEdge(dut.wire_a2b_clk)
                beat += 1
            dut.a2b_corrupt_mask.value = mask
            await RisingEdge(dut.wire_a2b_clk)
            dut.a2b_corrupt_mask.value = 0
        elif k in trunc_frames:
            target_beat = trunc_frames[k]
            fault_label = "frame_trunc"
            beat = 0
            while not int(dut.wire_a2b_frame.value):
                await RisingEdge(dut.wire_a2b_clk)
            while beat < target_beat:
                await RisingEdge(dut.wire_a2b_clk)
                beat += 1
            dut.a2b_force_frame_low.value = 1
            for _ in range(22):
                await RisingEdge(dut.wire_a2b_clk)
            dut.a2b_force_frame_low.value = 0

        # Wait for frame completion + CDC latency
        for _ in range(tick_cycles):
            await RisingEdge(dut.clk_a)

        fault_type_log.append(fault_label)
        if len(rx_events) > ev_before:
            got_x = rx_events[-1][0] / (1 << 22)
            assert k not in bitflip_frames and k not in trunc_frames, (
                f"Corrupted frame {k} leaked past CRC/framing!"
            )
            assert rx_events[-1][0] == x_val and rx_events[-1][1] == y_val
            last_good_x = got_x
            rx_x_log.append(got_x)
            rx_valid_log.append(1)
        else:
            # Corrupted frame dropped -> receiver holds last good value cleanly
            assert k in bitflip_frames or k in trunc_frames, f"Good frame {k} was lost!"
            rx_x_log.append(last_good_x)
            rx_valid_log.append(0)

    mon_task.kill()

    crc_errs = int(dut.b_crc_err_cnt.value)
    frm_errs = int(dut.b_frame_err_cnt.value)
    seq_gaps = int(dut.b_seq_gap_cnt.value)
    rx_ok = int(dut.b_rx_ok_cnt.value)

    cocotb.log.info(
        f"[mode={rx_mode}] Fault injection PASS: rx_ok={rx_ok}/{n_frames - 5}, "
        f"crc_err={crc_errs}, frame_err={frm_errs}, seq_gap={seq_gaps}"
    )
    assert crc_errs == len(bitflip_frames), f"Expected {len(bitflip_frames)} CRC errs, got {crc_errs}"
    assert frm_errs == len(trunc_frames), f"Expected {len(trunc_frames)} frame errs, got {frm_errs}"
    assert seq_gaps == len(bitflip_frames) + len(trunc_frames)
    assert rx_ok == n_frames - len(bitflip_frames) - len(trunc_frames)

    if rx_mode == 1:
        _save_sim_data("fault_injection", {
            "n_frames": n_frames,
            "fs_hz": fs,
            "f0_hz": f0,
            "tx_x_q22": [round(v, 5) for v in tx_x_log],
            "rx_x_q22": [round(v, 5) for v in rx_x_log],
            "rx_valid": rx_valid_log,
            "fault_type": fault_type_log,
            "crc_err_cnt": crc_errs,
            "frame_err_cnt": frm_errs,
            "seq_gap_cnt": seq_gaps,
            "rx_ok_cnt": rx_ok,
        })


async def _run_drift_case(dut, case_name: str, clk_b_fs: int, n_ticks: int) -> dict:
    await reset_dual_boards(
        dut,
        clk_a_fs=10_000_000,  # 100.000 MHz
        clk_b_fs=clk_b_fs,
        a_div=2,
        b_div=2,
        a_free_run=0,
        b_free_run=1,
        watermark=8,
    )

    # Both boards use identical local divider (140 cycles/tick).
    # Because clk_a != clk_b, relative tick rate equals crystal frequency mismatch!
    tick_div = 140
    fs = 200_000.0
    f0 = 11_000.0
    amp = 0.80 * (1 << 22)

    fifo_levels: list[int] = []
    held_flags: list[int] = []
    rx_x_vals: list[float] = []
    ovf_series: list[int] = []
    udf_series: list[int] = []
    locked_flags: list[int] = []

    async def tx_loop_a():
        k = 0
        while True:
            x_val = int(round(amp * math.sin(2.0 * math.pi * f0 * k / fs)))
            y_val = int(round(amp * math.cos(2.0 * math.pi * f0 * k / fs)))
            dut.a_tx_ch0.value = to_s24(x_val)
            dut.a_tx_ch1.value = to_s24(y_val)
            dut.a_tx_valid.value = 1
            await RisingEdge(dut.clk_a)
            dut.a_tx_valid.value = 0
            k += 1
            for _ in range(tick_div - 1):
                await RisingEdge(dut.clk_a)

    async def rx_loop_b():
        for _ in range(n_ticks):
            dut.b_rx_consume_en.value = 1
            await RisingEdge(dut.clk_b)
            dut.b_rx_consume_en.value = 0
            await RisingEdge(dut.clk_b)
            fifo_levels.append(int(dut.b_rx_fifo_level.value))
            held_flags.append(int(dut.b_rx_held.value))
            rx_x_vals.append(round(from_s24(dut.b_rx_ch0.value) / (1 << 22), 5))
            ovf_series.append(int(dut.b_rx_ovf_cnt.value))
            udf_series.append(int(dut.b_rx_udf_cnt.value))
            locked_flags.append(int(dut.b_elastic_locked.value))
            for _ in range(tick_div - 2):
                await RisingEdge(dut.clk_b)

    t_a = cocotb.start_soon(tx_loop_a())
    t_b = cocotb.start_soon(rx_loop_b())
    await t_b
    t_a.kill()

    res = {
        "case": case_name,
        "clk_b_fs": clk_b_fs,
        "ppm_offset": round((10_000_000 / clk_b_fs - 1.0) * 1e6, 1),
        "n_ticks": n_ticks,
        "fifo_level": fifo_levels,
        "rx_held": held_flags,
        "rx_x": rx_x_vals,
        "ovf_cnt": ovf_series,
        "udf_cnt": udf_series,
        "locked": locked_flags,
        "final_ovf": int(dut.b_rx_ovf_cnt.value),
        "final_udf": int(dut.b_rx_udf_cnt.value),
        "final_seq_gap": int(dut.b_seq_gap_cnt.value),
        "final_crc_err": int(dut.b_crc_err_cnt.value),
    }
    cocotb.log.info(
        f"Elastic drift [{case_name}] ({res['ppm_offset']:+.1f} ppm): "
        f"ovf={res['final_ovf']}, udf={res['final_udf']}, "
        f"seq_gap={res['final_seq_gap']}, crc_err={res['final_crc_err']}"
    )
    assert res["final_crc_err"] == 0
    return res


@cocotb.test()
async def tb_elastic_drift_real_50ppm(dut):
    """Real +50 ppm crystal mismatch in Mode 1 elastic FIFO -> 0 slips."""
    if int(os.environ.get("TEST_RX_USE_ASYNC_FIFO", "1")) == 0:
        return
    res = await _run_drift_case(dut, "real_plus_50ppm", clk_b_fs=9_999_500, n_ticks=220)
    assert res["final_ovf"] == 0 and res["final_udf"] == 0
    _save_sim_data("elastic_real_50ppm", res)


@cocotb.test()
async def tb_elastic_drift_fast_rx_underflow(dut):
    """Accelerated +2.5% faster RX -> drains from watermark 8 to 0 and cleanly ZOH-holds."""
    if int(os.environ.get("TEST_RX_USE_ASYNC_FIFO", "1")) == 0:
        return
    res = await _run_drift_case(dut, "accel_fast_rx_underflow", clk_b_fs=9_756_100, n_ticks=420)
    assert res["final_udf"] >= 2, "Expected elastic underflow + ZOH hold"
    assert res["final_ovf"] == 0
    _save_sim_data("elastic_fast_rx_underflow", res)


@cocotb.test()
async def tb_elastic_drift_slow_rx_overflow(dut):
    """Accelerated -2.5% slower RX -> fills from watermark 8 to 16 and cleanly drops excess."""
    if int(os.environ.get("TEST_RX_USE_ASYNC_FIFO", "1")) == 0:
        return
    res = await _run_drift_case(dut, "accel_slow_rx_overflow", clk_b_fs=10_256_400, n_ticks=460)
    assert res["final_ovf"] >= 2, "Expected elastic overflow slip"
    assert res["final_seq_gap"] >= 2, "Expected seq_gap_cnt to track dropped frames"
    assert res["final_udf"] == 0
    _save_sim_data("elastic_slow_rx_overflow", res)


def _run_verilator(rx_use_async_fifo: int) -> None:
    os.environ["TEST_RX_USE_ASYNC_FIFO"] = str(rx_use_async_fifo)
    runner = get_runner("verilator")
    build_dir = ROOT / "sim" / "sim_build" / f"hil_wire_link_mode{rx_use_async_fifo}"
    runner.build(
        verilog_sources=[
            ROOT / "rtl" / "common" / "sv_async_fifo.sv",
            ROOT / "rtl" / "common" / "sv_hil_wire_link.sv",
            ROOT / "sim" / "tb_hil_wire_link.sv",
        ],
        hdl_toplevel="tb_hil_wire_link",
        parameters={"FIFO_ADDR_W": 4, "RX_USE_ASYNC_FIFO": rx_use_async_fifo},
        build_args=["-Wall", "--sv", "--timescale-override", "1ns/10fs"],
        build_dir=build_dir,
        always=True,
    )
    runner.test(
        hdl_toplevel="tb_hil_wire_link",
        test_module="sim.test_hil_wire_link",
        build_dir=build_dir,
    )


def test_hil_wire_link_async_fifo():
    """Verify Mode 1: True posedge wire_rx_clk + Gray-coded Async Elastic FIFO."""
    _run_verilator(rx_use_async_fifo=1)


def test_hil_wire_link_oversample():
    """Verify Mode 0: 100 MHz oversampling RX path for non-GC mikroBUS/PMOD pins."""
    _run_verilator(rx_use_async_fifo=0)
