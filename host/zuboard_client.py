#!/usr/bin/env python3
"""Backwards-compatible facade & Stage 0 CLI for ZUBoard 1CG host clients.

Transport and domain clients are split cleanly into:
  - `host/zuboard_transport.py`: `ZUBoardTransport` (UDP AXI-Lite, AXI-DMA, DDR4 IPC)
  - `host/radar_client.py`     : `RadarClient` (Stage 2 Radar + Split-KalmanNet/IMM)
  - `host/imu_client.py`       : `ImuClient` (Level 2 R5F ESKF IPC + Level 3 SPI Master)

Existing scripts importing `ZUBoardClient` or Stage 0/2 constants from
`zuboard_client` continue to work with zero breaking changes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

# Ensure sibling modules under host/ resolve regardless of caller's sys.path
_HOST_DIR = str(Path(__file__).resolve().parent)
if _HOST_DIR not in sys.path:
    sys.path.insert(0, _HOST_DIR)

from zuboard_transport import (  # noqa: E402, F401
    CMD_DMA_CAP,
    CMD_DMA_RESEND,
    CMD_DMA_STREAM,
    CMD_DMA_TX_LOAD,
    CMD_IMM_READ,
    CMD_IPC_READ,
    CMD_IPC_WRITE,
    CMD_REG_READ,
    CMD_REG_WRITE,
    CMD_TRACK_READ,
    IPC_SLOT_IMU_CMD,
    IPC_SLOT_IMU_NAV,
    IPC_SLOT_RADAR_IMM,
    IPC_SLOT_RADAR_TRACK,
    PL_CLK_HZ,
    PL_SLOT_DMA,
    PL_SLOT_DSP,
    PL_SLOT_IMU_SPI,
    PL_SLOT_TBD_ARGS,
    PL_SLOT_TBD_CTRL,
    REG_CTRL,
    REG_FREQ_WORD,
    REG_PHASE_OFF,
    REG_PKT_LEN,
    REG_SAMPLE_CNT,
    REG_STATUS,
    REG_VERSION,
    RSP_DMA_CAP,
    RSP_DMA_STREAM,
    RSP_DMA_TX_LOAD,
    RSP_IMM_READ,
    RSP_IPC_READ,
    RSP_IPC_WRITE,
    RSP_REG_READ,
    RSP_REG_WRITE,
    RSP_TRACK_READ,
    SAMPLES_PER_PKT,
    ZUBoardTransport,
)
from radar_client import (  # noqa: E402, F401
    RADAR_CFAR_MODE_CA,
    RADAR_CFAR_MODE_GO,
    RADAR_CFAR_MODE_NAMES,
    RADAR_CFAR_MODE_OS_MED,
    RADAR_CFAR_MODE_SO,
    RADAR_CTRL_DET_FIFO_CLR,
    RADAR_CTRL_DMA_SPARSE,
    RADAR_CTRL_ECHO_CONT,
    RADAR_CTRL_ECHO_START,
    RADAR_CTRL_MTI_EN,
    RADAR_CTRL_SOFT_RESET,
    RADAR_CTRL_SRC_SEL,
    RADAR_CTRL_WIN_DOPPLER,
    RADAR_CTRL_WIN_RANGE,
    RADAR_IMM_MAILBOX_ADDR,
    RADAR_IMM_MAILBOX_BYTES,
    RADAR_IMM_MAILBOX_MAGIC,
    RADAR_IMM_SLOT_BYTES,
    RADAR_MAX_TRACKS,
    RADAR_STATUS_AXIS_TX_OVF,
    RADAR_STATUS_DET_EMPTY,
    RADAR_STATUS_DET_FULL,
    RADAR_STATUS_DET_OVERFLOW,
    RADAR_STATUS_ECHO_BUSY,
    RADAR_STATUS_RDM_BUSY,
    RADAR_TRACK_MAILBOX_ADDR,
    RADAR_TRACK_MAILBOX_BYTES,
    RADAR_TRACK_MAILBOX_MAGIC,
    RADAR_TRACK_MAILBOX_VERSION,
    RADAR_TRACK_SLOT_BYTES,
    RADAR_TRK_COASTING,
    RADAR_TRK_CONFIRMED,
    RADAR_TRK_FREE,
    RADAR_TRK_STATUS_NAMES,
    RADAR_TRK_TENTATIVE,
    REG_RADAR_CFAR_CFG,
    REG_RADAR_CFAR_MIN_POW,
    REG_RADAR_CPI_COUNT,
    REG_RADAR_CTRL,
    REG_RADAR_DET_FIFO_META,
    REG_RADAR_DET_FIFO_NOISE,
    REG_RADAR_DET_FIFO_POP,
    REG_RADAR_DET_FIFO_POW,
    REG_RADAR_ECHO_CLUT_TGT,
    REG_RADAR_ECHO_CPI_COUNT,
    REG_RADAR_ECHO_NOISE_CFG,
    REG_RADAR_ECHO_SEED,
    REG_RADAR_GRID_INFO,
    REG_RADAR_SCRATCH,
    REG_RADAR_STATUS,
    REG_RADAR_TGT0_AMP,
    REG_RADAR_TGT0_PHASE_D,
    REG_RADAR_TGT0_PHASE_R,
    REG_RADAR_TGT1_AMP,
    REG_RADAR_TGT1_PHASE_D,
    REG_RADAR_TGT1_PHASE_R,
    REG_RADAR_TGT2_AMP,
    REG_RADAR_TGT2_PHASE_D,
    REG_RADAR_TGT2_PHASE_R,
    REG_RADAR_TGT3_AMP,
    REG_RADAR_TGT3_PHASE_D,
    REG_RADAR_TGT3_PHASE_R,
    REG_RADAR_VERSION,
    STAGE2_CFAR_CFG,
    STAGE2_CFAR_MIN_POW,
    STAGE2_CPI_COUNT,
    STAGE2_CTRL,
    STAGE2_DET_FIFO_META,
    STAGE2_DET_FIFO_NOISE,
    STAGE2_DET_FIFO_POP,
    STAGE2_DET_FIFO_POW,
    STAGE2_ECHO_CLUT_TGT,
    STAGE2_ECHO_CPI_COUNT,
    STAGE2_ECHO_NOISE_CFG,
    STAGE2_ECHO_SEED,
    STAGE2_EXPECTED_VERSION,
    STAGE2_GRID_INFO,
    STAGE2_SCRATCH,
    STAGE2_STATUS,
    STAGE2_TGT0_AMP,
    STAGE2_TGT0_PHASE_D,
    STAGE2_TGT0_PHASE_R,
    STAGE2_TGT1_AMP,
    STAGE2_TGT1_PHASE_D,
    STAGE2_TGT1_PHASE_R,
    STAGE2_TGT2_AMP,
    STAGE2_TGT2_PHASE_D,
    STAGE2_TGT2_PHASE_R,
    STAGE2_TGT3_AMP,
    STAGE2_TGT3_PHASE_D,
    STAGE2_TGT3_PHASE_R,
    STAGE2_VERSION,
    STAGE2_VERSION_REG,
    RadarClient,
    RadarImmMailbox,
    RadarImmSlot,
    RadarTrackMailbox,
    RadarTrackSlot,
    _bin_to_phase_inc_u32,
    make_empty_radar_track_mailbox,
    pack_track_mailbox,
    parse_imm_mailbox,
    parse_track_mailbox,
    unpack_radar_track_mailbox,
)
from imu_client import (  # noqa: E402, F401
    IMU_CMD_FLAG_AI_ADAPT,
    IMU_CMD_FLAG_BARO_VALID,
    IMU_CMD_FLAG_GNSS_VALID,
    IMU_CMD_FLAG_ODO_VALID,
    IMU_CMD_FLAG_RESET,
    IMU_CMD_FLAG_SPHERICAL,
    IMU_CMD_FLAG_STRAPDOWN,
    IMU_CMD_FLAG_USE_SPI,
    IMU_CMD_FLAG_ZUPT_HINT,
    IMU_NAV_CMD_ADDR,
    IMU_NAV_CMD_BYTES,
    IMU_NAV_CMD_MAGIC,
    IMU_NAV_MAILBOX_ADDR,
    IMU_NAV_MAILBOX_BYTES,
    IMU_NAV_MAILBOX_MAGIC,
    IMU_NAV_MAILBOX_VERSION,
    IMU_SPI_VERSION,
    IMU_STS_AI_ACTIVE,
    IMU_STS_ESKF_LOCKED,
    IMU_STS_SLEW_HOLD,
    IMU_STS_SPI_ONLINE,
    IMU_STS_TCN_ACTIVE,
    IMU_STS_ZUPT_ACTIVE,
    REG_IMU_SPI_AY_AZ,
    REG_IMU_SPI_CTRL,
    REG_IMU_SPI_GX_GY,
    REG_IMU_SPI_GZ_SEQ,
    REG_IMU_SPI_RX_DATA,
    REG_IMU_SPI_STATUS,
    REG_IMU_SPI_TEMP_AX,
    REG_IMU_SPI_TS_HI,
    REG_IMU_SPI_TS_LO,
    REG_IMU_SPI_TX_CMD,
    REG_IMU_SPI_VERSION,
    ImuClient,
    ImuNavCmd,
    ImuNavMailbox,
    pack_imu_nav_cmd,
    pack_imu_nav_mailbox,
    parse_imu_nav_cmd,
    parse_imu_nav_mailbox,
)


class ZUBoardClient(RadarClient, ImuClient):
    """Unified backwards-compatible client combining `ZUBoardTransport`, `RadarClient`, and `ImuClient`."""


def main() -> None:
    ap = argparse.ArgumentParser(description="ZUBoard 1CG Stage 0 UDP Client")
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--freq-hz", type=float, default=1_000_000.0, help="NCO frequency in Hz")
    ap.add_argument("--samples", type=int, default=2048)
    ap.add_argument("--mock", action="store_true", help="Run offline without physical board")
    ap.add_argument("--no-plot", action="store_true", help="Skip matplotlib window")
    args = ap.parse_args()

    client = ZUBoardClient(host=args.host, port=args.port, mock=args.mock)
    ver = client.reg_read(REG_VERSION)
    print(f"Connected ({'MOCK' if args.mock else args.host}): VERSION = 0x{ver:08X}")

    ftw = client.set_nco_freq(args.freq_hz)
    actual_hz = ftw / (2**32) * PL_CLK_HZ
    print(f"Programmed NCO: target={args.freq_hz:.2f} Hz, actual={actual_hz:.4f} Hz (FTW=0x{ftw:08X})")

    iq = client.capture_iq(args.samples)
    win = np.hanning(len(iq))
    spec = np.fft.fftshift(np.fft.fft(iq * win))
    freqs_mhz = np.fft.fftshift(np.fft.fftfreq(len(iq), d=1.0 / PL_CLK_HZ)) / 1e6
    spec_db = 20.0 * np.log10(np.abs(spec) / np.max(np.abs(spec)) + 1e-15)
    peak_mhz = freqs_mhz[int(np.argmax(spec_db))]
    print(
        f"Captured {len(iq)} I/Q samples | Peak spectrum = {peak_mhz:.6f} MHz | "
        f"Peak mag = {np.max(np.abs(iq)):.1f} LSB"
    )

    if not args.no_plot:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6))
        ax1.plot(iq.real[:256], label="I (cos)")
        ax1.plot(iq.imag[:256], label="Q (sin)")
        ax1.set_title(f"ZUBoard 1CG NCO Capture ({actual_hz/1e3:.3f} kHz)")
        ax1.set_xlabel("Sample")
        ax1.set_ylabel("Q1.15 LSB")
        ax1.legend()
        ax1.grid(True)

        ax2.plot(freqs_mhz, spec_db)
        ax2.set_xlabel("Frequency (MHz)")
        ax2.set_ylabel("Magnitude (dBFS)")
        ax2.set_ylim(-120, 5)
        ax2.grid(True)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
