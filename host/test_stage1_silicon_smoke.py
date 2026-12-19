"""Post-Boot Live-Silicon Hardware-in-the-Loop (HIL) Smoke Gate for Stage 1 v5.

Run right after `PROJECT=stage1_mems make boot` via:
    make test-stage1-silicon

Verifies in ~2 seconds against real AMD ZUBoard 1CG silicon (192.168.1.10:5000):
  1. PL INT8 TCN register signature (0xF4[15:8] == 0xA5) & hardware version.
  2. 0-LSB bit-exact parity across all 70 thermal hysteresis cycle steps vs.
     sim/pl_tcn_int8_vectors.json (catches any Vivado DSP48E2/SRL synthesis drift!).
  3. Live CTRL[15] hardware enable gating (0xF0 == 0 while 0xFC retains raw bias).
  4. 16-frame 3-axis DMA capture at 100 Hz (boxcar_log2=13) decoded cleanly through
     decode_hw_frames() with finite, physical zero-rate residuals.
"""

from __future__ import annotations

import math
import os
import struct
import time

import numpy as np
import pytest

from host.generate_hil_imu_csvs import decode_hw_frames, program_cvg_preset, set_turbo_decim
from host.imu_client import (
    IMU_CMD_FLAG_BARO_VALID,
    IMU_CMD_FLAG_GNSS_VALID,
    IMU_CMD_FLAG_RESET,
    ImuClient,
    ImuNavCmd,
)
from host.run_lunar_gnc_mc_silicon import (
    CTRL_AGC,
    CTRL_AXIS_BCAST,
    CTRL_CLQ,
    CTRL_CLQ_SLEW_FREEZE,
    CTRL_FTR,
    CTRL_NOTCH_2F0,
    CTRL_PI_LOAD,
    CTRL_PL_TCN_EN,
    CTRL_PLL,
    CTRL_RUN,
    CTRL_SOFT_RST,
    CTRL_STATE_LOAD,
    CTRL_STREAM_RATE,
    CTRL_TRIAD_EN,
    verify_pl_int8_tcn_silicon,
)
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import PRESETS

BOARD_IP = os.environ.get("ZUBOARD_IP", "192.168.1.10")
BOARD_PORT = int(os.environ.get("ZUBOARD_PORT", "5000"))


@pytest.fixture(scope="module")
def hw_client() -> ZUBoardClient:
    client = ZUBoardClient(host=BOARD_IP, port=BOARD_PORT, timeout=4.0, mock=False)
    ver = int(client.reg_read(0xEC))
    assert ver == 0x5A550104, f"Expected Stage 1 VER=0x5A550104, got 0x{ver:08X}"
    return client


def test_silicon_pl_int8_tcn_zero_lsb_and_ctrl15_gating(hw_client: ZUBoardClient) -> None:
    """Assert 0-LSB live silicon match across all 70 thermal-cycle vectors and CTRL[15] gating."""
    res = verify_pl_int8_tcn_silicon(hw_client)
    assert res["source"] == "live_zuboard_1cg_silicon"
    assert res["has_pl_tcn"] is True
    assert res["steps"] == 70
    assert res["max_lsb_diff"] == 0, f"Live silicon TCN diverged by {res['max_lsb_diff']} LSB!"
    assert res["ctrl15_gating_ok"] is True
    assert res["cancellation_pct"] >= 98.0


def test_silicon_100hz_boxcar13_dma_capture_and_decode(hw_client: ZUBoardClient) -> None:
    """Capture 16 live 3-axis frames at 100 Hz (boxcar_log2=13) and verify decode_hw_frames()."""
    p = PRESETS["drg_11khz_q100k"]
    decim = 10_000
    boxcar_log2 = 13
    fs_hw = 100.0
    ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | CTRL_NOTCH_2F0 | CTRL_PL_TCN_EN

    hw_client.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
    time.sleep(0.01)
    program_cvg_preset(hw_client, p, decim=decim, lpf_shift=8, pkt_frames=16, enable_noise=False)
    set_turbo_decim(hw_client, decim=decim, lpf_shift=8, tick_div=32, boxcar_log2=boxcar_log2)
    hw_client.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
    hw_client.reg_write(0x00, CTRL_TRIAD_EN | CTRL_RUN | ctrl_en)
    time.sleep(0.15)
    _ = hw_client.capture_words(16 * 24)
    hw_client.reg_write(0x00, CTRL_TRIAD_EN | CTRL_RUN | ctrl_en | CTRL_STREAM_RATE | CTRL_CLQ_SLEW_FREEZE)

    tx_zero = np.zeros(16 * 3, dtype="<u4")
    rx = hw_client.dma_stream(tx_zero, 16 * 24).reshape(16, 3, 8)
    omega_zero = np.zeros(16, dtype=np.float64)
    for ax in range(3):
        dec = decode_hw_frames(rx[:, ax, :], p, fs_hw, omega_zero, boxcar_log2=boxcar_log2)
        assert np.all(np.isfinite(dec.omega_ff_dps))
        mean_dps = float(np.mean(dec.omega_ff_dps))
        std_dps = float(np.std(dec.omega_ff_dps))
        if ax == 0:
            mean_err = abs(mean_dps - float(p.anisodamp_bias_dps))
            assert mean_err < 0.002, f"Axis 0 bias mismatch vs preset: {mean_err:.5f} dps"
        else:
            assert abs(mean_dps) < 0.1, f"Axis {ax} unexpected bias: {mean_dps:.5f} dps"
        assert std_dps < 0.002, f"Axis {ax} noiseless boxcar13 std too high: {std_dps:.5f} dps"


def test_silicon_r5f_gnc_flight_computer_wcet_and_actuators() -> None:
    """Verify live 500 MHz Cortex-R5F bare-metal GNC Flight Computer (0x474E4335, HW TTC WCET < 200 us)."""
    flag_gnc_fc_en = 1 << 9
    flag_flex_notch_en = 1 << 10
    expected_magic = 0x474E4335

    def f2u(val: float) -> int:
        return struct.unpack("<I", struct.pack("<f", float(val)))[0]

    def u2f(bits: int) -> float:
        return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]

    cli = ImuClient(BOARD_IP, BOARD_PORT, timeout=2.0)
    try:
        mb0 = cli.read_imu_nav()
        base_step = mb0.last_step_id + 100
        us_samples: list[float] = []
        max_thr = 0.0
        max_gim_deg = 0.0
        hw_wcet_us = 0.0

        for i in range(1, 52):
            step_id = base_step + i
            seq_even = 2 * step_id
            frac = (i - 1) / 50.0
            t_cur = 120.0 + frac * 150.0
            alt = 2200.0 * (1.0 - 0.94 * frac)
            vz = -180.0 * (1.0 - 0.78 * frac)
            flags = flag_gnc_fc_en | flag_flex_notch_en | IMU_CMD_FLAG_BARO_VALID
            if i == 1:
                flags |= IMU_CMD_FLAG_RESET | IMU_CMD_FLAG_GNSS_VALID
            elif i % 5 == 0:
                flags |= IMU_CMD_FLAG_GNSS_VALID
            cmd = ImuNavCmd(
                seq_begin=seq_even,
                step_id=step_id,
                flags=flags,
                dt_s=0.01,
                w_meas_rads=(
                    0.04 * math.sin(2.0 * math.pi * 14.2 * i * 0.01),
                    0.06 * math.cos(0.4 * i * 0.01),
                    -0.03 * math.sin(0.3 * i * 0.01),
                ),
                f_meas_mps2=(0.8, -0.4, 18.5 if alt < 900.0 else 11.2),
                gnss_pos_m=(350.0 * (1.0 - frac), -140.0 * (1.0 - frac), alt),
                alt_baro_m=alt,
                init_vel_mps=(-15.0, 6.0, vz),
                reserved_cmd=(f2u(alt), f2u(vz), f2u(t_cur)),
                seq_end=seq_even,
            )
            cli.write_imu_cmd(cmd)
            got = False
            for _ in range(40):
                mb = cli.read_imu_nav()
                if mb.last_step_id == step_id:
                    tail = mb.reserved_tail
                    assert tail[0] == expected_magic, f"Expected GNC magic 0x{expected_magic:08X}, got 0x{tail[0]:08X}"
                    if i > 1:
                        last_us = tail[1] * 0.1
                        hw_wcet_us = tail[2] * 0.1
                        thr = u2f(tail[3])
                        gy_deg = math.degrees(u2f(tail[4]))
                        assert math.isfinite(thr) and 0.0 <= thr <= 1.0
                        assert math.isfinite(gy_deg)
                        us_samples.append(last_us)
                        max_thr = max(max_thr, thr)
                        max_gim_deg = max(max_gim_deg, abs(gy_deg))
                    got = True
                    break
                time.sleep(0.0005)
            assert got, f"Timed out waiting for R5F GNC step_id={step_id}"

        assert len(us_samples) == 50
        assert 0.0 < hw_wcet_us < 200.0, f"Live R5F HW TTC WCET {hw_wcet_us:.1f} us exceeded 200 us budget!"
        assert max_thr > 0.1, f"Expected active TVC burn throttle, got max={max_thr:.4f}"
        assert max_gim_deg > 0.1, f"Expected active gimbal authority, got max={max_gim_deg:.4f} deg"
    finally:
        cli.close()
