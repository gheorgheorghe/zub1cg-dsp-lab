"""cocotb + Verilator testbench for Level 3 sv_imu_spi_master (ICM-42688-P & LSM6DSO)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

try:
    from cocotb_tools.runner import get_runner
except ImportError:
    from cocotb.runner import get_runner

REG_CTRL    = 0x00
REG_TX_CMD  = 0x04
REG_RX_DATA = 0x08
REG_STATUS  = 0x0C
REG_TS_LO   = 0x10
REG_TS_HI   = 0x14
REG_TEMP_AX = 0x18
REG_AY_AZ   = 0x1C
REG_GX_GY   = 0x20
REG_GZ_SEQ  = 0x24
REG_VERSION = 0x3C


def _s16(val: int) -> int:
    val &= 0xFFFF
    return val - 0x10000 if (val & 0x8000) else val


async def axil_write(dut, addr: int, data: int) -> None:
    dut.s_axi_awaddr.value = addr
    dut.s_axi_awvalid.value = 1
    dut.s_axi_wdata.value = data
    dut.s_axi_wstrb.value = 0xF
    dut.s_axi_wvalid.value = 1
    dut.s_axi_bready.value = 1
    aw_done = False
    w_done = False
    while not (aw_done and w_done):
        await RisingEdge(dut.aclk)
        if not aw_done and int(dut.s_axi_awready.value):
            aw_done = True
            dut.s_axi_awvalid.value = 0
        if not w_done and int(dut.s_axi_wready.value):
            w_done = True
            dut.s_axi_wvalid.value = 0
    while not int(dut.s_axi_bvalid.value):
        await RisingEdge(dut.aclk)
    await RisingEdge(dut.aclk)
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
    while not int(dut.s_axi_rvalid.value):
        await RisingEdge(dut.aclk)
    val = int(dut.s_axi_rdata.value)
    await RisingEdge(dut.aclk)
    dut.s_axi_rready.value = 0
    return val


class BehavioralIMUSlave:
    """Cycle-accurate SPI Mode 0 / Mode 3 slave mimicking TDK ICM-42688-P & LSM6DSO."""

    def __init__(self, dut, cpol: int = 1, cpha: int = 1, little_endian: bool = False) -> None:
        self.dut = dut
        self.cpol = cpol
        self.cpha = cpha
        self.le = little_endian
        self.regs: dict[int, int] = {
            0x75: 0x47,  # ICM-42688-P WHO_AM_I
            0x0F: 0x6C,  # LSM6DSO WHO_AM_I
            0x4F: 0x00,  # GYRO_CONFIG0
        }
        self.burst_payload: list[int] = [0] * 14
        self.burst_base_reg: int = 0x1D if not little_endian else 0x20
        self.written_regs: list[tuple[int, int]] = []
        self._stop = False

    def set_sensor_sample(self, temp: int, ax: int, ay: int, az: int, gx: int, gy: int, gz: int) -> None:
        fmt = "<7h" if self.le else ">7h"
        self.burst_payload = list(struct.pack(fmt, temp, ax, ay, az, gx, gy, gz))

    async def run(self) -> None:
        self.dut.spi_miso_i.value = 0
        prev_cs = 1
        prev_sck = self.cpol
        bit_cnt = 0
        byte_cnt = 0
        rx_byte = 0
        tx_byte = 0
        cmd_is_read = False
        cmd_addr = 0

        while not self._stop:
            await RisingEdge(self.dut.aclk)
            cs = int(self.dut.spi_cs_n_o.value)
            sck = int(self.dut.spi_sck_o.value)

            if cs == 1:
                bit_cnt = 0
                byte_cnt = 0
                rx_byte = 0
                tx_byte = 0
                self.dut.spi_miso_i.value = 0
                prev_cs = cs
                prev_sck = sck
                continue

            if prev_cs == 1 and cs == 0:
                bit_cnt = 0
                byte_cnt = 0
                rx_byte = 0
                tx_byte = 0
                self.dut.spi_miso_i.value = 0

            sck_rise = (prev_sck == 0 and sck == 1)
            sck_fall = (prev_sck == 1 and sck == 0)

            # Determine sample edge & shift edge for Mode 0 (0,0) vs Mode 3 (1,1)
            # Mode 0: sample on rising, shift on falling
            # Mode 3: shift on falling (leading), sample on rising (trailing)
            sample_edge = sck_rise
            shift_edge = sck_fall

            if shift_edge and byte_cnt >= 1:
                self.dut.spi_miso_i.value = (tx_byte >> (7 - bit_cnt)) & 1

            if sample_edge:
                mosi = int(self.dut.spi_mosi_o.value)
                rx_byte = ((rx_byte << 1) | mosi) & 0xFF
                bit_cnt += 1
                if bit_cnt == 8:
                    bit_cnt = 0
                    if byte_cnt == 0:
                        cmd_is_read = bool(rx_byte & 0x80)
                        cmd_addr = rx_byte & 0x7F
                        if cmd_is_read:
                            if cmd_addr == self.burst_base_reg:
                                tx_byte = self.burst_payload[0]
                            else:
                                tx_byte = self.regs.get(cmd_addr, 0xA5)
                        else:
                            tx_byte = 0x00
                        # For Mode 0 (CPHA=0), drive MSB immediately before next rising edge
                        if self.cpha == 0:
                            self.dut.spi_miso_i.value = (tx_byte >> 7) & 1
                    else:
                        if not cmd_is_read:
                            self.regs[cmd_addr] = rx_byte
                            self.written_regs.append((cmd_addr, rx_byte))
                        elif cmd_addr == self.burst_base_reg and byte_cnt < 14:
                            tx_byte = self.burst_payload[byte_cnt]
                            if self.cpha == 0:
                                self.dut.spi_miso_i.value = (tx_byte >> 7) & 1
                    byte_cnt += 1
                    rx_byte = 0

            prev_cs = cs
            prev_sck = sck


async def reset_dut(dut) -> None:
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
    dut.m_axis_tready.value = 1
    dut.spi_miso_i.value = 0
    dut.imu_drdy_i.value = 0
    for _ in range(6):
        await RisingEdge(dut.aclk)
    dut.aresetn.value = 1
    for _ in range(4):
        await RisingEdge(dut.aclk)


@cocotb.test()
async def tb_icm42688_manual_and_drdy_burst(dut):
    """Verify WHO_AM_I, config write, DRDY 64-bit timestamping, 15B burst, AXIS & atomic snapshot."""
    cocotb.start_soon(Clock(dut.aclk, 5, units="ns").start())  # 200 MHz
    await reset_dut(dut)

    slave = BehavioralIMUSlave(dut, cpol=1, cpha=1, little_endian=False)
    slave_task = cocotb.start_soon(slave.run())

    # 1. Check VERSION register
    ver = await axil_read(dut, REG_VERSION)
    assert ver == 0x5A550301, f"Unexpected VERSION 0x{ver:08X}"

    # 2. Configure Mode 3, clk_div=2 (fast sim), burst_cmd=0x9D, en=1, rst_n=1
    ctrl_val = (0x9D << 16) | (2 << 8) | (1 << 6) | (1 << 3) | (1 << 2) | (1 << 0)
    await axil_write(dut, REG_CTRL, ctrl_val)

    # 3. Manual WHO_AM_I read (0x75 | 0x80 = 0xF5) -> expect 0x47
    await axil_write(dut, REG_TX_CMD, 0xF500)
    for _ in range(300):
        st = await axil_read(dut, REG_STATUS)
        if (st & 0x2) and not (st & 0x1):
            break
    rx = await axil_read(dut, REG_RX_DATA)
    assert (rx & 0xFF) == 0x47, f"Expected ICM-42688-P WHO_AM_I=0x47, got 0x{rx:04X}"

    # 4. Manual config write: GYRO_CONFIG0 (0x4F) = 0x06
    await axil_write(dut, REG_TX_CMD, 0x4F06)
    for _ in range(300):
        st = await axil_read(dut, REG_STATUS)
        if (st & 0x2) and not (st & 0x1):
            break
    assert slave.regs[0x4F] == 0x06, f"Slave reg 0x4F mismatch: 0x{slave.regs[0x4F]:02X}"

    # 5. Enable autonomous DRDY 15-byte burst mode (CTRL[1] = 1)
    await axil_write(dut, REG_CTRL, ctrl_val | (1 << 1))

    # Capture AXI4-Stream packets concurrently
    axis_pkts: list[list[int]] = []
    async def axis_sink():
        cur = []
        while len(axis_pkts) < 4:
            await RisingEdge(dut.aclk)
            if int(dut.m_axis_tvalid.value) and int(dut.m_axis_tready.value):
                cur.append(int(dut.m_axis_tdata.value))
                if int(dut.m_axis_tlast.value):
                    axis_pkts.append(cur)
                    cur = []
    sink_task = cocotb.start_soon(axis_sink())

    test_samples = [
        (2540,  1024,  -512,  16384,   120,  -340,   560),
        (2545, -2048,  3072,  16200, -1500,  2200,  -900),
        (2550,  4096, -4096,  15900,  8192, -8192, 12345),
        (2555,  -100,   200,  16390,   -12,    34,   -56),
    ]

    prev_ts = 0
    captured_log = []
    for idx, samp in enumerate(test_samples):
        slave.set_sensor_sample(*samp)
        # Pulse hardware DRDY rising edge
        dut.imu_drdy_i.value = 1
        for _ in range(4):
            await RisingEdge(dut.aclk)
        dut.imu_drdy_i.value = 0

        # Wait for irq_drdy_done_o pulse
        irq_seen = False
        for _ in range(1500):
            await RisingEdge(dut.aclk)
            if int(dut.irq_drdy_done_o.value):
                irq_seen = True
                break
        assert irq_seen, f"DRDY burst {idx} timed out waiting for irq_drdy_done_o"

        # Test ZERO-TEAR ATOMIC SNAPSHOT on sample #1:
        # Read TS_LO for sample #1, then trigger sample #2 burst BEFORE reading 0x14..0x24!
        ts_lo = await axil_read(dut, REG_TS_LO)
        ts_hi = await axil_read(dut, REG_TS_HI)
        temp_ax = await axil_read(dut, REG_TEMP_AX)
        ay_az = await axil_read(dut, REG_AY_AZ)
        gx_gy = await axil_read(dut, REG_GX_GY)
        gz_seq = await axil_read(dut, REG_GZ_SEQ)

        ts64 = (ts_hi << 32) | ts_lo
        got = (
            _s16(temp_ax >> 16), _s16(temp_ax),
            _s16(ay_az >> 16),   _s16(ay_az),
            _s16(gx_gy >> 16),   _s16(gx_gy),
            _s16(gz_seq >> 16),
        )
        seq = gz_seq & 0xFFFF
        assert seq == idx + 1, f"Expected seq={idx+1}, got {seq}"
        assert got == samp, f"Sample {idx} mismatch: got {got} vs expected {samp}"
        assert ts64 > prev_ts, f"Timestamp not monotonic: {ts64} <= {prev_ts}"
        prev_ts = ts64
        captured_log.append({"seq": seq, "ts_cycles": ts64, "got": list(got), "expected": list(samp)})

    await sink_task
    assert len(axis_pkts) == 4
    for idx, pkt in enumerate(axis_pkts):
        assert len(pkt) == 6
        assert (pkt[5] & 0xFFFF) == idx + 1

    # 6. Explicit Mid-Read Atomic Snapshot Tear-Resistance Check:
    # Latch snapshot for sample 4 (seq=4), fire sample 5 while reading, verify seq stays 4!
    ts_lo_snap = await axil_read(dut, REG_TS_LO)
    slave.set_sensor_sample(9999, 7777, -7777, 8888, 1111, 2222, 3333)
    dut.imu_drdy_i.value = 1
    for _ in range(4):
        await RisingEdge(dut.aclk)
    dut.imu_drdy_i.value = 0
    for _ in range(1500):
        await RisingEdge(dut.aclk)
        if int(dut.irq_drdy_done_o.value):
            break
    # Now finish reading the frozen snapshot of sample 4!
    gz_seq_snap = await axil_read(dut, REG_GZ_SEQ)
    assert (gz_seq_snap & 0xFFFF) == 4, f"Snapshot tore! Expected seq=4, got {gz_seq_snap & 0xFFFF}"
    assert _s16(gz_seq_snap >> 16) == test_samples[3][6]
    # Next read of TS_LO must cleanly latch sample 5!
    _ = await axil_read(dut, REG_TS_LO)
    gz_seq_new = await axil_read(dut, REG_GZ_SEQ)
    assert (gz_seq_new & 0xFFFF) == 5 and _s16(gz_seq_new >> 16) == 3333

    slave._stop = True
    await slave_task
    cocotb.log.info(f"PASS ICM-42688-P Mode 3 + Zero-Tear Snapshot + AXIS ({len(captured_log)} bursts verified)")


@cocotb.test()
async def tb_lsm6dso_mode0_little_endian(dut):
    """Verify SPI Mode 0 (CPOL=0, CPHA=0) + little-endian packing for ST LSM6DSO Click."""
    cocotb.start_soon(Clock(dut.aclk, 5, units="ns").start())
    await reset_dut(dut)

    slave = BehavioralIMUSlave(dut, cpol=0, cpha=0, little_endian=True)
    slave_task = cocotb.start_soon(slave.run())

    # Mode 0 (cpol=0, cpha=0), LE=1 (bit 5), auto_burst=1 (bit 1), burst_cmd=0xA0 (0x20|0x80)
    ctrl_val = (0xA0 << 16) | (2 << 8) | (1 << 6) | (1 << 5) | (1 << 1) | (1 << 0)
    await axil_write(dut, REG_CTRL, ctrl_val)

    samp = (-123, 4567, -8910, 16380, 321, -654, 987)
    slave.set_sensor_sample(*samp)
    dut.imu_drdy_i.value = 1
    for _ in range(4):
        await RisingEdge(dut.aclk)
    dut.imu_drdy_i.value = 0

    for _ in range(1500):
        await RisingEdge(dut.aclk)
        if int(dut.irq_drdy_done_o.value):
            break

    _ = await axil_read(dut, REG_TS_LO)
    temp_ax = await axil_read(dut, REG_TEMP_AX)
    ay_az = await axil_read(dut, REG_AY_AZ)
    gx_gy = await axil_read(dut, REG_GX_GY)
    gz_seq = await axil_read(dut, REG_GZ_SEQ)
    got = (
        _s16(temp_ax >> 16), _s16(temp_ax),
        _s16(ay_az >> 16),   _s16(ay_az),
        _s16(gx_gy >> 16),   _s16(gx_gy),
        _s16(gz_seq >> 16),
    )
    assert got == samp, f"LSM6DSO Mode 0 LE mismatch: got {got} vs {samp}"

    slave._stop = True
    await slave_task
    cocotb.log.info("PASS LSM6DSO Mode 0 Little-Endian burst verified")


def test_imu_spi_master() -> None:
    repo = Path(__file__).resolve().parents[1]
    runner = get_runner("verilator")
    runner.build(
        verilog_sources=[
            repo / "rtl" / "common" / "sv_axil_slave_if.sv",
            repo / "rtl" / "robotics_io" / "sv_imu_spi_master.sv",
        ],
        hdl_toplevel="sv_imu_spi_master",
        build_dir=repo / "sim" / "build_imu_spi_master",
        always=True,
    )
    runner.test(
        hdl_toplevel="sv_imu_spi_master",
        test_module="test_imu_spi_master",
    )


if __name__ == "__main__":
    test_imu_spi_master()
