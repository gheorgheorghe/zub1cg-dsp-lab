#!/usr/bin/env python3
"""IMU / MEMS Navigation domain client for ZUBoard 1CG (Level 2 R5F ESKF + Level 3 SPI Master).

Matches:
  - `sw/common/imu_nav_mailbox.h` (128 B A53->R5F cmd @ IPC slot 2, 256 B R5F->A53 nav @ IPC slot 3)
  - `rtl/robotics_io/sv_imu_spi_master.sv` (64 B AXI4-Lite @ PL_SLOT_IMU_SPI = 0x40000)
"""

from __future__ import annotations

from dataclasses import dataclass
import struct

from zuboard_transport import (
    IMU_BATCH_FLAG_FLUSH_AI,
    IMU_BATCH_FLAG_LAST_ONLY,
    IPC_SLOT_IMU_CMD,
    IPC_SLOT_IMU_NAV,
    PL_SLOT_IMU_SPI,
    ZUBoardTransport,
)

# Shared LPDDR4 IMU Navigation Mailbox ABI (sw/common/imu_nav_mailbox.h)
IMU_NAV_CMD_ADDR        = 0x3FE01000
IMU_NAV_MAILBOX_ADDR    = 0x3FE01100
IMU_NAV_CMD_MAGIC       = 0x494D5543  # 'IMUC'
IMU_NAV_MAILBOX_MAGIC   = 0x494D554E  # 'IMUN'
IMU_NAV_MAILBOX_VERSION = 0x00010200
IMU_NAV_CMD_BYTES       = 128
IMU_NAV_MAILBOX_BYTES   = 256

# Command flags (imu_nav_cmd_t.flags)
IMU_CMD_FLAG_RESET      = 1 << 0
IMU_CMD_FLAG_GNSS_VALID = 1 << 1
IMU_CMD_FLAG_ODO_VALID  = 1 << 2
IMU_CMD_FLAG_BARO_VALID = 1 << 3
IMU_CMD_FLAG_ZUPT_HINT  = 1 << 4
IMU_CMD_FLAG_SPHERICAL  = 1 << 5
IMU_CMD_FLAG_AI_ADAPT   = 1 << 6
IMU_CMD_FLAG_STRAPDOWN  = 1 << 7
IMU_CMD_FLAG_USE_SPI    = 1 << 8

# Telemetry status flags (imu_nav_mailbox_t.status_flags)
IMU_STS_ESKF_LOCKED     = 1 << 0
IMU_STS_AI_ACTIVE       = 1 << 1
IMU_STS_TCN_ACTIVE      = 1 << 2
IMU_STS_SPI_ONLINE      = 1 << 3
IMU_STS_ZUPT_ACTIVE     = 1 << 4
IMU_STS_SLEW_HOLD       = 1 << 5

# Level 3 PL SPI Master registers (rtl/robotics_io/sv_imu_spi_master.sv)
REG_IMU_SPI_CTRL    = 0x00
REG_IMU_SPI_TX_CMD  = 0x04
REG_IMU_SPI_RX_DATA = 0x08
REG_IMU_SPI_STATUS  = 0x0C
REG_IMU_SPI_TS_LO   = 0x10
REG_IMU_SPI_TS_HI   = 0x14
REG_IMU_SPI_TEMP_AX = 0x18
REG_IMU_SPI_AY_AZ   = 0x1C
REG_IMU_SPI_GX_GY   = 0x20
REG_IMU_SPI_GZ_SEQ  = 0x24
REG_IMU_SPI_VERSION = 0x3C
IMU_SPI_VERSION     = 0x5A550301

_IMU_CMD_FMT = "<5I23f4I"        # 20 + 92 + 16 = 128 bytes
_IMU_NAV_FMT = "<6I27f2i10Ihh2I5hhI12I"  # 256 bytes

assert struct.calcsize(_IMU_CMD_FMT) == IMU_NAV_CMD_BYTES
assert struct.calcsize(_IMU_NAV_FMT) == IMU_NAV_MAILBOX_BYTES


def _s16(val: int) -> int:
    v = int(val) & 0xFFFF
    return v - 0x10000 if v >= 0x8000 else v


@dataclass
class ImuNavCmd:
    """128-byte A53 -> R5F command & sensor input slot matching `imu_nav_cmd_t`."""

    magic: int = IMU_NAV_CMD_MAGIC
    version: int = IMU_NAV_MAILBOX_VERSION
    seq_begin: int = 0
    step_id: int = 0
    flags: int = 0
    dt_s: float = 0.01
    w_meas_rads: tuple[float, float, float] = (0.0, 0.0, 0.0)
    f_meas_mps2: tuple[float, float, float] = (0.0, 0.0, 9.80665)
    gnss_pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    v_odo_mps: float = 0.0
    alt_baro_m: float = 0.0
    init_vel_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    init_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    sig_a_nom: float = 0.05
    sig_g_nom: float = 0.005
    sig_bg_rw: float = 1e-5
    bg0_std: float = 0.01
    reserved_cmd: tuple[int, int, int] = (0, 0, 0)
    seq_end: int = 0


@dataclass
class ImuNavMailbox:
    """256-byte R5F -> A53 navigation telemetry mailbox matching `imu_nav_mailbox_t`."""

    magic: int = IMU_NAV_MAILBOX_MAGIC
    version: int = IMU_NAV_MAILBOX_VERSION
    seq_begin: int = 0
    last_step_id: int = 0
    status_flags: int = 0
    total_steps: int = 0
    pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vel_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    ba_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bg_rads: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pos_std_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    att_std_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    q_acc_mult: float = 1.0
    q_gyr_mult: float = 1.0
    r_nhc_mult: float = 1.0
    r_grav_mult: float = 1.0
    p_zupt: float = 0.0
    tcn_bias_mdph: int = 0
    selfcal_bias_mdph: int = 0
    eskf_last_us: int = 0
    eskf_max_us: int = 0
    ai_slice_last_us: int = 0
    ai_slice_max_us: int = 0
    tcn_slice_max_us: int = 0
    loop_wcet_us: int = 0
    ai_eval_count: int = 0
    spi_sample_seq: int = 0
    spi_ts_lo: int = 0
    spi_ts_hi: int = 0
    spi_temp_raw: int = 0
    spi_pad: int = 0
    reserved_mid: tuple[int, int] = (0, 0)
    ai_raw_q10: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
    reserved_q10: int = 0
    pl_status: int = 0
    reserved_tail: tuple[int, ...] = (0,) * 11
    seq_end: int = 0

    @property
    def spi_ts_u64(self) -> int:
        return ((self.spi_ts_hi & 0xFFFFFFFF) << 32) | (self.spi_ts_lo & 0xFFFFFFFF)


def pack_imu_nav_cmd(cmd: ImuNavCmd) -> bytes:
    """Serialize `ImuNavCmd` into exact 128-byte little-endian C ABI bytes."""
    blob = struct.pack(
        _IMU_CMD_FMT,
        cmd.magic & 0xFFFFFFFF,
        cmd.version & 0xFFFFFFFF,
        cmd.seq_begin & 0xFFFFFFFF,
        cmd.step_id & 0xFFFFFFFF,
        cmd.flags & 0xFFFFFFFF,
        float(cmd.dt_s),
        *(float(v) for v in cmd.w_meas_rads),
        *(float(v) for v in cmd.f_meas_mps2),
        *(float(v) for v in cmd.gnss_pos_m),
        float(cmd.v_odo_mps),
        float(cmd.alt_baro_m),
        *(float(v) for v in cmd.init_vel_mps),
        *(float(v) for v in cmd.init_quat),
        float(cmd.sig_a_nom),
        float(cmd.sig_g_nom),
        float(cmd.sig_bg_rw),
        float(cmd.bg0_std),
        *(int(v) & 0xFFFFFFFF for v in cmd.reserved_cmd),
        cmd.seq_end & 0xFFFFFFFF,
    )
    assert len(blob) == IMU_NAV_CMD_BYTES
    return blob


def parse_imu_nav_cmd(payload: bytes, strict: bool = True) -> ImuNavCmd:
    """Unpack a 128-byte `imu_nav_cmd_t` binary payload."""
    if len(payload) < IMU_NAV_CMD_BYTES:
        raise ValueError(f"IMU cmd payload too short: {len(payload)} < {IMU_NAV_CMD_BYTES}")
    vals = struct.unpack_from(_IMU_CMD_FMT, payload, 0)
    magic, version, seq_begin, step_id, flags = vals[0:5]
    seq_end = vals[31]
    if strict:
        if magic != IMU_NAV_CMD_MAGIC:
            raise ValueError(f"Invalid IMU cmd magic: 0x{magic:08X}")
        if seq_begin != seq_end or (seq_begin & 1) != 0:
            raise ValueError(f"Torn IMU cmd seqlock: {seq_begin} vs {seq_end}")
    return ImuNavCmd(
        magic=magic,
        version=version,
        seq_begin=seq_begin,
        step_id=step_id,
        flags=flags,
        dt_s=vals[5],
        w_meas_rads=(vals[6], vals[7], vals[8]),
        f_meas_mps2=(vals[9], vals[10], vals[11]),
        gnss_pos_m=(vals[12], vals[13], vals[14]),
        v_odo_mps=vals[15],
        alt_baro_m=vals[16],
        init_vel_mps=(vals[17], vals[18], vals[19]),
        init_quat=(vals[20], vals[21], vals[22], vals[23]),
        sig_a_nom=vals[24],
        sig_g_nom=vals[25],
        sig_bg_rw=vals[26],
        bg0_std=vals[27],
        reserved_cmd=(vals[28], vals[29], vals[30]),
        seq_end=seq_end,
    )


def pack_imu_nav_mailbox(mb: ImuNavMailbox) -> bytes:
    """Serialize `ImuNavMailbox` into exact 256-byte little-endian C ABI bytes."""
    tail = list(mb.reserved_tail[:11])
    if len(tail) < 11:
        tail.extend([0] * (11 - len(tail)))
    blob = struct.pack(
        _IMU_NAV_FMT,
        mb.magic & 0xFFFFFFFF,
        mb.version & 0xFFFFFFFF,
        mb.seq_begin & 0xFFFFFFFF,
        mb.last_step_id & 0xFFFFFFFF,
        mb.status_flags & 0xFFFFFFFF,
        mb.total_steps & 0xFFFFFFFF,
        *(float(v) for v in mb.pos_m),
        *(float(v) for v in mb.vel_mps),
        *(float(v) for v in mb.quat),
        *(float(v) for v in mb.ba_mps2),
        *(float(v) for v in mb.bg_rads),
        *(float(v) for v in mb.pos_std_m),
        *(float(v) for v in mb.att_std_rad),
        float(mb.q_acc_mult),
        float(mb.q_gyr_mult),
        float(mb.r_nhc_mult),
        float(mb.r_grav_mult),
        float(mb.p_zupt),
        int(mb.tcn_bias_mdph),
        int(mb.selfcal_bias_mdph),
        mb.eskf_last_us & 0xFFFFFFFF,
        mb.eskf_max_us & 0xFFFFFFFF,
        mb.ai_slice_last_us & 0xFFFFFFFF,
        mb.ai_slice_max_us & 0xFFFFFFFF,
        mb.tcn_slice_max_us & 0xFFFFFFFF,
        mb.loop_wcet_us & 0xFFFFFFFF,
        mb.ai_eval_count & 0xFFFFFFFF,
        mb.spi_sample_seq & 0xFFFFFFFF,
        mb.spi_ts_lo & 0xFFFFFFFF,
        mb.spi_ts_hi & 0xFFFFFFFF,
        max(-32768, min(32767, int(mb.spi_temp_raw))),
        max(-32768, min(32767, int(mb.spi_pad))),
        mb.reserved_mid[0] & 0xFFFFFFFF,
        mb.reserved_mid[1] & 0xFFFFFFFF,
        *(max(-32768, min(32767, int(v))) for v in mb.ai_raw_q10),
        max(-32768, min(32767, int(mb.reserved_q10))),
        mb.pl_status & 0xFFFFFFFF,
        *(int(v) & 0xFFFFFFFF for v in tail),
        mb.seq_end & 0xFFFFFFFF,
    )
    assert len(blob) == IMU_NAV_MAILBOX_BYTES
    return blob


def parse_imu_nav_mailbox(payload: bytes, strict: bool = True) -> ImuNavMailbox:
    """Unpack and validate a 256-byte `imu_nav_mailbox_t` binary payload."""
    if len(payload) < IMU_NAV_MAILBOX_BYTES:
        raise ValueError(f"IMU nav payload too short: {len(payload)} < {IMU_NAV_MAILBOX_BYTES}")
    v = struct.unpack_from(_IMU_NAV_FMT, payload, 0)
    magic, version, seq_begin, last_step_id, status_flags, total_steps = v[0:6]
    seq_end = v[67]
    if strict:
        if magic != IMU_NAV_MAILBOX_MAGIC:
            raise ValueError(f"Invalid IMU nav magic: 0x{magic:08X}")
        if seq_begin != seq_end or (seq_begin & 1) != 0:
            raise ValueError(f"Torn IMU nav seqlock: {seq_begin} vs {seq_end}")
    return ImuNavMailbox(
        magic=magic,
        version=version,
        seq_begin=seq_begin,
        last_step_id=last_step_id,
        status_flags=status_flags,
        total_steps=total_steps,
        pos_m=(v[6], v[7], v[8]),
        vel_mps=(v[9], v[10], v[11]),
        quat=(v[12], v[13], v[14], v[15]),
        ba_mps2=(v[16], v[17], v[18]),
        bg_rads=(v[19], v[20], v[21]),
        pos_std_m=(v[22], v[23], v[24]),
        att_std_rad=(v[25], v[26], v[27]),
        q_acc_mult=v[28],
        q_gyr_mult=v[29],
        r_nhc_mult=v[30],
        r_grav_mult=v[31],
        p_zupt=v[32],
        tcn_bias_mdph=v[33],
        selfcal_bias_mdph=v[34],
        eskf_last_us=v[35],
        eskf_max_us=v[36],
        ai_slice_last_us=v[37],
        ai_slice_max_us=v[38],
        tcn_slice_max_us=v[39],
        loop_wcet_us=v[40],
        ai_eval_count=v[41],
        spi_sample_seq=v[42],
        spi_ts_lo=v[43],
        spi_ts_hi=v[44],
        spi_temp_raw=v[45],
        spi_pad=v[46],
        reserved_mid=(v[47], v[48]),
        ai_raw_q10=(v[49], v[50], v[51], v[52], v[53]),
        reserved_q10=v[54],
        pl_status=v[55],
        reserved_tail=tuple(v[56:67]),
        seq_end=seq_end,
    )


class ImuClient(ZUBoardTransport):
    """Domain client for ZUBoard 1CG IMU (Level 2 R5F ESKF IPC + Level 3 PL SPI Master)."""

    def write_imu_cmd(self, cmd: ImuNavCmd) -> int:
        """Publish an `ImuNavCmd` to R5F via `CMD_IPC_WRITE` (slot `IPC_SLOT_IMU_CMD`)."""
        return self.ipc_write(IPC_SLOT_IMU_CMD, pack_imu_nav_cmd(cmd))

    def read_imu_nav(self, retries: int = 3, strict: bool = True) -> ImuNavMailbox:
        """Read & parse 256-byte R5F IMU navigation telemetry via `CMD_IPC_READ` (slot `IPC_SLOT_IMU_NAV`)."""
        if self.mock and IPC_SLOT_IMU_NAV not in self._mock_ipc_slots:
            return ImuNavMailbox(seq_begin=2, seq_end=2)
        raw = self.ipc_read(IPC_SLOT_IMU_NAV, expected_bytes=IMU_NAV_MAILBOX_BYTES, retries=retries)
        return parse_imu_nav_mailbox(raw, strict=strict)

    def batch_imu_steps(
        self,
        cmds: list[ImuNavCmd],
        *,
        flush_ai: bool = True,
        last_only: bool = False,
        strict: bool = True,
        retries: int = 3,
    ) -> list[ImuNavMailbox]:
        """Run a list of `ImuNavCmd` steps back-to-back on Cortex-R5F via `CMD_IPC_BATCH (0x0C)`.

        Automatically chunks commands into MTU-safe 10-step UDP batches (1,280 B payload).
        When `last_only=True`, returns only the final `[ImuNavMailbox]` (minimizing UDP traffic).
        """
        if not cmds:
            return []
        if self.mock:
            out = [ImuNavMailbox(seq_begin=2, seq_end=2, last_step_id=c.step_id) for c in cmds]
            return [out[-1]] if last_only else out

        base_flags = IMU_BATCH_FLAG_FLUSH_AI if flush_ai else 0
        results: list[ImuNavMailbox] = []
        max_per_pkt = 10
        for i0 in range(0, len(cmds), max_per_pkt):
            chunk = cmds[i0 : i0 + max_per_pkt]
            is_last_chunk = (i0 + len(chunk)) >= len(cmds)
            pkt_flags = base_flags | (IMU_BATCH_FLAG_LAST_ONLY if last_only else 0)
            blob = b"".join(pack_imu_nav_cmd(c) for c in chunk)
            raw = self.ipc_batch_raw(blob, len(chunk), flags=pkt_flags, retries=retries)
            if last_only:
                if is_last_chunk:
                    results.append(parse_imu_nav_mailbox(raw[:IMU_NAV_MAILBOX_BYTES], strict=strict))
            else:
                for k in range(len(chunk)):
                    off = k * IMU_NAV_MAILBOX_BYTES
                    results.append(
                        parse_imu_nav_mailbox(raw[off : off + IMU_NAV_MAILBOX_BYTES], strict=strict)
                    )
        return results

    def spi_reg_read(self, offset: int, *, slot: int = PL_SLOT_IMU_SPI) -> int:
        """Read a register from `sv_imu_spi_master` at the given PL AXI-Lite slot."""
        return self.reg_read(offset, slot=slot)

    def spi_reg_write(self, offset: int, value: int, *, slot: int = PL_SLOT_IMU_SPI) -> int:
        """Write a register on `sv_imu_spi_master` at the given PL AXI-Lite slot."""
        return self.reg_write(offset, value, slot=slot)

    def read_spi_sample(self, *, slot: int = PL_SLOT_IMU_SPI) -> dict[str, int]:
        """Perform an atomic zero-tear 6-word snapshot read (`0x10..0x24`) from `sv_imu_spi_master`."""
        ts_lo = self.spi_reg_read(REG_IMU_SPI_TS_LO, slot=slot)
        ts_hi = self.spi_reg_read(REG_IMU_SPI_TS_HI, slot=slot)
        temp_ax = self.spi_reg_read(REG_IMU_SPI_TEMP_AX, slot=slot)
        ay_az = self.spi_reg_read(REG_IMU_SPI_AY_AZ, slot=slot)
        gx_gy = self.spi_reg_read(REG_IMU_SPI_GX_GY, slot=slot)
        gz_seq = self.spi_reg_read(REG_IMU_SPI_GZ_SEQ, slot=slot)
        return {
            "ts_u64": ((ts_hi & 0xFFFFFFFF) << 32) | (ts_lo & 0xFFFFFFFF),
            "temp_raw": _s16(temp_ax >> 16),
            "ax_raw": _s16(temp_ax),
            "ay_raw": _s16(ay_az >> 16),
            "az_raw": _s16(ay_az),
            "gx_raw": _s16(gx_gy >> 16),
            "gy_raw": _s16(gx_gy),
            "gz_raw": _s16(gz_seq >> 16),
            "seq": gz_seq & 0xFFFF,
        }
