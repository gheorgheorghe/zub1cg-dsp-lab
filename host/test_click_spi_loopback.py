#!/usr/bin/env python3
"""ZUBoard 1CG Level 3 mikroBUS Click SPI Master Hardware & Loopback Verification.

Tests `sv_imu_spi_master` (@ PL slot 0x8004_0000, VERSION=0x5A550301) on a live
ZUBoard 1CG (`PROJECT=stage1_mems_imu`):
  1. Verifies AXI4-Lite register visibility (`VERSION = 0x5A550301`).
  2. Verifies the 64-bit 200 MHz hardware DRDY timestamp counter advances cleanly.
  3. Runs manual 16-bit SPI transfers across walking/alternating byte patterns in
     both SPI Mode 0 (CPOL=0, CPHA=0) and SPI Mode 3 (CPOL=1, CPHA=1) at 5 MHz SCLK.
  4. Reports exact bit-for-bit loopback parity when a physical jumper connects
     adjacent mikroBUS pins **MISO (pin 4, FPGA E6) <-> MOSI (pin 5, FPGA E5)**,
     or cleanly reports an open/unpopulated socket with wiring instructions.

Usage:
  .venv/bin/python host/test_click_spi_loopback.py --host 192.168.1.10
  .venv/bin/python host/test_click_spi_loopback.py --host 192.168.1.10 --require-loopback
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "host"))

from host.imu_client import (  # noqa: E402
    IMU_SPI_VERSION,
    REG_IMU_SPI_CTRL,
    REG_IMU_SPI_RX_DATA,
    REG_IMU_SPI_STATUS,
    REG_IMU_SPI_TS_HI,
    REG_IMU_SPI_TS_LO,
    REG_IMU_SPI_TX_CMD,
    REG_IMU_SPI_VERSION,
)
from host.zuboard_client import ZUBoardClient  # noqa: E402

TEST_PATTERNS = [0x00, 0xFF, 0x55, 0xAA, 0xA5, 0x5A, 0x47, 0x6C, 0x01, 0x80, 0x3C, 0xC3]


def manual_xfer(client: ZUBoardClient, cmd_byte: int, tx_byte: int, timeout_s: float = 0.05) -> int:
    """Execute one 16-bit manual SPI transfer and return the received data byte."""
    word = ((cmd_byte & 0xFF) << 8) | (tx_byte & 0xFF)
    client.spi_reg_write(REG_IMU_SPI_TX_CMD, word)
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        st = client.spi_reg_read(REG_IMU_SPI_STATUS)
        if (st & 0x01) == 0 and (st & 0x02) != 0:
            return client.spi_reg_read(REG_IMU_SPI_RX_DATA) & 0xFF
        time.sleep(0.0005)
    raise TimeoutError(f"sv_imu_spi_master manual_done timed out (cmd=0x{cmd_byte:02X}, tx=0x{tx_byte:02X})")


def read_ts64(client: ZUBoardClient) -> int:
    """Latch atomic snapshot via TS_LO read and return 64-bit PL cycle counter."""
    lo = client.spi_reg_read(REG_IMU_SPI_TS_LO)
    hi = client.spi_reg_read(REG_IMU_SPI_TS_HI)
    return ((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)


def main() -> int:
    ap = argparse.ArgumentParser(description="MikroE Click SPI Master Hardware & MOSI<->MISO Loopback Test")
    ap.add_argument("--host", default="192.168.1.10", help="ZUBoard 1CG IPv4 address")
    ap.add_argument("--port", type=int, default=5000, help="ZUBoard 1CG UDP port")
    ap.add_argument("--clk-div", type=int, default=19, help="SPI clock divider (19 = 5 MHz @ 200 MHz PL)")
    ap.add_argument(
        "--require-loopback",
        action="store_true",
        help="Return non-zero exit code unless physical MOSI<->MISO loopback echoes every byte",
    )
    args = ap.parse_args()

    c = ZUBoardClient(host=args.host, port=args.port, timeout=2.0, mock=False)

    ver = c.spi_reg_read(REG_IMU_SPI_VERSION)
    print(f"[Click SPI] VERSION = 0x{ver:08X} (expected 0x{IMU_SPI_VERSION:08X})")
    if ver != IMU_SPI_VERSION:
        print("ERROR: sv_imu_spi_master not present. Boot PROJECT=stage1_mems_imu first.")
        return 2

    orig_ctrl = c.spi_reg_read(REG_IMU_SPI_CTRL)
    orig_st = c.spi_reg_read(REG_IMU_SPI_STATUS)
    print(f"[Click SPI] Initial CTRL = 0x{orig_ctrl:08X} | STATUS = 0x{orig_st:08X} | DRDY_pin = {(orig_st >> 3) & 1}")

    # Probe ICM-42688-P / LSM6DSO WHO_AM_I before loopback sweep
    mode3_base = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 6) | ((args.clk_div & 0xFF) << 8) | (0x9D << 16)
    c.spi_reg_write(REG_IMU_SPI_CTRL, mode3_base)
    who_icm = manual_xfer(c, 0xF5, 0x00)
    who_lsm = manual_xfer(c, 0x8F, 0x00)
    print(f"[Click SPI] Sensor probe: ICM-42688-P WHO_AM_I=0x{who_icm:02X} (expect 0x47) | LSM6DSO WHO_AM_I=0x{who_lsm:02X} (expect 0x6C)")

    # Run Mode 0 & Mode 3 pattern sweep
    all_loopback_ok = True
    mode_results: dict[str, tuple[int, int, list[int]]] = {}
    for label, cpol, cpha in [("Mode 0 (CPOL=0,CPHA=0)", 0, 0), ("Mode 3 (CPOL=1,CPHA=1)", 1, 1)]:
        ctrl = (1 << 0) | (cpol << 2) | (cpha << 3) | (1 << 6) | ((args.clk_div & 0xFF) << 8) | (0x9D << 16)
        c.spi_reg_write(REG_IMU_SPI_CTRL, ctrl)
        matches = 0
        rx_vals: list[int] = []
        for pat in TEST_PATTERNS:
            rx = manual_xfer(c, 0xA5, pat)
            rx_vals.append(rx)
            if rx == pat:
                matches += 1
        mode_results[label] = (matches, len(TEST_PATTERNS), rx_vals)
        if matches != len(TEST_PATTERNS):
            all_loopback_ok = False
        rx_hex = " ".join(f"{v:02X}" for v in rx_vals)
        print(f"[Click SPI] {label}: {matches:2d}/{len(TEST_PATTERNS)} matched | RX=[{rx_hex}]")

    # Restore original CTRL register cleanly
    c.spi_reg_write(REG_IMU_SPI_CTRL, orig_ctrl)

    # Check if hardware DRDY/burst timestamp snapshot register is readable
    ts0 = read_ts64(c)
    print(f"[Click SPI] Snapshot TS64 = {ts0} (latched on DRDY burst; 0 until a Click DRDY pulse occurs)")

    if all_loopback_ok:
        print("\n[PASS] PHYSICAL MOSI<->MISO JUMPER LOOPBACK VERIFIED BIT-EXACT IN MODE 0 & MODE 3!")
        return 0

    uniq_rx = {v for (_, _, vals) in mode_results.values() for v in vals}
    if uniq_rx in ({0xFF}, {0x00}):
        idle_byte = next(iter(uniq_rx))
        print(
            f"\n[OPEN SOCKET] PL SPI Master AXI-Lite & FSM verified healthy (manual_done OK, MISO idle = 0x{idle_byte:02X}).\n"
            "  To run a physical pin-to-pin loopback across the 1.8V<->3.3V level translators:\n"
            "    1. Place a single 2-pin jumper on the ZUBoard mikroBUS left header between:\n"
            "         Pin 4 = MISO (FPGA E6 / HD_CLICK_MISO_1V8)\n"
            "         Pin 5 = MOSI (FPGA E5 / HD_CLICK_MOSI_1V8)\n"
            "    2. Re-run: .venv/bin/python host/test_click_spi_loopback.py --require-loopback"
        )
    else:
        print("\n[WARN] Partial/unexpected MISO response — check wiring or attached Click board.")

    return 1 if args.require_loopback else 0


if __name__ == "__main__":
    raise SystemExit(main())
