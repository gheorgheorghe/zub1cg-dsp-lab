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
    IMU_BATCH_FLAG_COMPACT,
    IMU_BATCH_FLAG_FLUSH_AI,
    IMU_BATCH_FLAG_LAST_ONLY,
    IMU_BATCH_FLAG_STAGE_ONLY,
    IMU_BATCH_OFFSET_SHIFT,
    IMU_NAV_BATCH_MAX_CMDS,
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
IMU_CMD_FLAG_STRAPDOWN      = 1 << 7
IMU_CMD_FLAG_USE_SPI        = 1 << 8
IMU_NAV_FLAG_GNC_FC_EN      = 1 << 9
IMU_NAV_FLAG_FLEX_NOTCH_EN  = 1 << 10
IMU_NAV_FLAG_GNC_EXT_NAV    = 1 << 11
IMU_NAV_FLAG_GNC_SINGLE_F32 = 1 << 12
IMU_NAV_FLAG_GNC_CLOSED_6DOF = 1 << 13
IMU_NAV_FLAG_GNC_PLANT_DISP = 1 << 14
IMU_GNC_MAGIC               = 0x474E4335

# Packed GNC phase_flags status bits (r5f_gnc_flight_computer.h)
R5F_GNC_PFLAG_CLOSED_6DOF   = 1 << 13
R5F_GNC_PFLAG_PLANT_LANDED  = 1 << 14
R5F_GNC_PFLAG_PROP_DEPLETED = 1 << 15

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
_IMU_COMPACT_FMT = "<I10f2I"     # 4 + 40 + 8 = 52 bytes (imu_nav_compact_step_t)
_IMU_NAV_FMT = "<6I27f2i10Ihh2I5hhI12I"  # 256 bytes

_IMU_CMD_STRUCT = struct.Struct(_IMU_CMD_FMT)
_IMU_COMPACT_STRUCT = struct.Struct(_IMU_COMPACT_FMT)
_IMU_NAV_STRUCT = struct.Struct(_IMU_NAV_FMT)
_F32_TO_U32_STRUCT = struct.Struct("<f")
_U32_STRUCT = struct.Struct("<I")

assert _IMU_CMD_STRUCT.size == IMU_NAV_CMD_BYTES
assert _IMU_COMPACT_STRUCT.size == 52
assert _IMU_NAV_STRUCT.size == IMU_NAV_MAILBOX_BYTES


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

    def decode_closed_6dof(self) -> dict[str, float | bool | int]:
        """Unpack true 6-DOF booster plant position and touchdown flags when `IMU_NAV_FLAG_GNC_CLOSED_6DOF` is active."""
        pflags = int(self.reserved_tail[9]) & 0xFFFFFFFF
        active = bool(pflags & R5F_GNC_PFLAG_CLOSED_6DOF)
        landed = bool(pflags & R5F_GNC_PFLAG_PLANT_LANDED)
        prop_depleted = bool(pflags & R5F_GNC_PFLAG_PROP_DEPLETED)
        if active:
            pe = _F32_TO_U32_STRUCT.unpack(_U32_STRUCT.pack(int(self.reserved_mid[0]) & 0xFFFFFFFF))[0]
            pn = _F32_TO_U32_STRUCT.unpack(_U32_STRUCT.pack(int(self.reserved_mid[1]) & 0xFFFFFFFF))[0]
            pu = _F32_TO_U32_STRUCT.unpack(_U32_STRUCT.pack(int(self.reserved_tail[10]) & 0xFFFFFFFF))[0]
            tilt_deg = ((pflags >> 16) & 0xFF) / 2.5
            speed_mps = ((pflags >> 24) & 0xFF) / 4.0
        else:
            pe, pn, pu = float(self.pos_m[0]), float(self.pos_m[1]), float(self.pos_m[2])
            tilt_deg = 0.0
            speed_mps = 0.0
        return {
            "active": active,
            "landed": landed,
            "prop_depleted": prop_depleted,
            "phase": int(pflags & 0xFF),
            "plant_pos_m": (float(pe), float(pn), float(pu)),
            "tilt_deg": float(tilt_deg),
            "speed_mps": float(speed_mps),
        }


def pack_closed_6dof_reset_disp(
    dp0_m: tuple[float, float, float],
    wind_east_mps: float = 0.0,
    wind_north_mps: float = 0.0,
    thrust_scale: float = 1.0,
    isp_scale: float = 1.0,
) -> tuple[int, int, int]:
    """Pack estimator initial offset `dp0_m` (1 cm LSB), wind-gust shear `(E, N)` (0.01 m/s LSB),
    and engine thrust/Isp scale deltas (`0.2%` LSB, ±25.4% range) into `reserved_cmd[0..2]`."""
    def _i16_u16(val: float, scale: float) -> int:
        q = int(round(float(val) * scale))
        q = max(-32768, min(32767, q))
        return q & 0xFFFF

    def _i8_u8(delta_frac: float) -> int:
        q = int(round(float(delta_frac) / 0.002))
        q = max(-127, min(127, q))
        return q & 0xFF

    dp_e = _i16_u16(dp0_m[0], 100.0)
    dp_n = _i16_u16(dp0_m[1], 100.0)
    dp_u = _i16_u16(dp0_m[2], 100.0)
    w_e = _i16_u16(wind_east_mps, 100.0)
    w_n = _i16_u16(wind_north_mps, 100.0)
    d_thr = _i8_u8(float(thrust_scale) - 1.0)
    d_isp = _i8_u8(float(isp_scale) - 1.0)
    w0 = dp_e | (dp_n << 16)
    w1 = dp_u | (w_e << 16)
    w2 = w_n | (d_thr << 16) | (d_isp << 24)
    return (w0 & 0xFFFFFFFF, w1 & 0xFFFFFFFF, w2 & 0xFFFFFFFF)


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


def pack_imu_compact_step(cmd: ImuNavCmd) -> bytes:
    """Serialize `ImuNavCmd` into bit-exact 52-byte `imu_nav_compact_step_t` bytes."""
    fl = cmd.flags & 0xFFFFFFFF
    if fl & IMU_NAV_FLAG_GNC_FC_EN:
        aux1_bits = cmd.reserved_cmd[1] & 0xFFFFFFFF
    else:
        aux1_bits = _U32_STRUCT.unpack(_F32_TO_U32_STRUCT.pack(cmd.v_odo_mps))[0]
    w0, w1, w2 = cmd.w_meas_rads
    f0, f1, f2 = cmd.f_meas_mps2
    g0, g1, g2 = cmd.gnss_pos_m
    return _IMU_COMPACT_STRUCT.pack(
        fl,
        w0,
        w1,
        w2,
        f0,
        f1,
        f2,
        g0,
        g1,
        g2,
        cmd.alt_baro_m,
        aux1_bits,
        cmd.reserved_cmd[2] & 0xFFFFFFFF,
    )


def _can_pack_compact_run(chunk: list[ImuNavCmd]) -> bool:
    """Return True if `chunk` can be losslessly represented via 52-byte `IMU_BATCH_FLAG_COMPACT`."""
    if not chunk:
        return False
    pack_f32 = _F32_TO_U32_STRUCT.pack
    dt0_bits = pack_f32(chunk[0].dt_s)
    base_id = chunk[0].step_id & 0xFFFFFFFF
    for k, c in enumerate(chunk):
        if c.flags & IMU_CMD_FLAG_RESET:
            return False
        if ((base_id + k) & 0xFFFFFFFF) != (c.step_id & 0xFFFFFFFF):
            return False
        if pack_f32(c.dt_s) != dt0_bits:
            return False
        if c.reserved_cmd[0] != 0:
            return False
    return True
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
    v = _IMU_NAV_STRUCT.unpack_from(payload, 0)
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
        sample_each_batch: bool = False,
        allow_compact: bool = True,
        ring_batch_size: int = 27,
        strict: bool = True,
        retries: int = 3,
    ) -> list[ImuNavMailbox]:
        """Run a list of `ImuNavCmd` steps back-to-back on Cortex-R5F via `CMD_IPC_BATCH (0x0C)`.

        Uses 52-byte bit-exact `IMU_BATCH_FLAG_COMPACT` packets (up to 27 steps per single
        1,424 B Ethernet packet, or up to 32 steps staged into the 32-command DDR4 ring via
        `IMU_BATCH_FLAG_STAGE_ONLY`) and falls back automatically to full 128-byte commands
        for `RESET` or non-uniform steps.

        When `sample_each_batch=True`, requests `IMU_BATCH_FLAG_LAST_ONLY` on every batch
        packet (preserving full 170x+ RT single-packet RX speed) while collecting the
        256-byte mailbox returned at the tail of every batch chunk (~3.7 Hz @ 100 Hz).
        """
        if not cmds:
            return []
        if self.mock:
            out = [ImuNavMailbox(seq_begin=2, seq_end=2, last_step_id=c.step_id) for c in cmds]
            if last_only:
                return [out[-1]]
            if sample_each_batch:
                ring_m = max(1, min(IMU_NAV_BATCH_MAX_CMDS, int(ring_batch_size)))
                sampled = [out[min(len(out) - 1, k + ring_m - 1)] for k in range(0, len(out), ring_m)]
                return sampled
            return out

        ring_max = max(1, min(IMU_NAV_BATCH_MAX_CMDS, int(ring_batch_size)))
        base_flags = IMU_BATCH_FLAG_FLUSH_AI if flush_ai else 0
        results: list[ImuNavMailbox] = []
        idx = 0
        n_total = len(cmds)
        use_tail_rx = bool(last_only or sample_each_batch)
        while idx < n_total:
            # Separate any RESET step or build a contiguous batch up to ring_max (<= 32)
            if cmds[idx].flags & IMU_CMD_FLAG_RESET:
                # Can bundle RESET + up to 10 following full 128B steps in one 11-cmd packet (or 32 via stage)
                take = min(min(ring_max, 11), n_total - idx)
                chunk = cmds[idx : idx + take]
                use_compact = False
            else:
                take = min(ring_max, n_total - idx)
                chunk = cmds[idx : idx + take]
                # Stop before any mid-stream RESET if use_compact would be blocked
                for j in range(1, len(chunk)):
                    if chunk[j].flags & IMU_CMD_FLAG_RESET:
                        chunk = chunk[:j]
                        break
                use_compact = bool(allow_compact and _can_pack_compact_run(chunk))
                if not use_compact and len(chunk) > 11 and ring_max <= 27:
                    chunk = chunk[:11]

            idx += len(chunk)
            is_last_batch = idx >= n_total
            max_per_pkt = 27 if use_compact else 11

            # Stage any overflow sub-packets into the 32-cmd ring before the final trigger packet
            off = 0
            raw = b""
            while off < len(chunk):
                sub = chunk[off : off + max_per_pkt]
                is_trigger = (off + len(sub)) >= len(chunk)
                pkt_flags = base_flags | ((off & 0xFF) << IMU_BATCH_OFFSET_SHIFT)
                if use_compact:
                    pkt_flags |= IMU_BATCH_FLAG_COMPACT
                if not is_trigger:
                    pkt_flags |= IMU_BATCH_FLAG_STAGE_ONLY
                elif use_tail_rx:
                    pkt_flags |= IMU_BATCH_FLAG_LAST_ONLY

                blob = (
                    b"".join(pack_imu_compact_step(c) for c in sub)
                    if use_compact
                    else b"".join(pack_imu_nav_cmd(c) for c in sub)
                )
                raw = self.ipc_batch_raw(
                    blob,
                    len(sub),
                    flags=pkt_flags,
                    base_step_id=sub[0].step_id,
                    dt_s=sub[0].dt_s,
                    retries=retries,
                )
                off += len(sub)

            if last_only:
                if is_last_batch:
                    results.append(parse_imu_nav_mailbox(raw[:IMU_NAV_MAILBOX_BYTES], strict=strict))
            elif sample_each_batch:
                results.append(parse_imu_nav_mailbox(raw[:IMU_NAV_MAILBOX_BYTES], strict=strict))
            else:
                for k in range(len(chunk)):
                    boff = k * IMU_NAV_MAILBOX_BYTES
                    results.append(
                        parse_imu_nav_mailbox(raw[boff : boff + IMU_NAV_MAILBOX_BYTES], strict=strict)
                    )
        return results

    def prepare_imu_batch_packets(
        self,
        cmds: list[ImuNavCmd],
        *,
        flush_ai: bool = True,
        last_only: bool = False,
        sample_each_batch: bool = False,
        allow_compact: bool = True,
        ring_batch_size: int = 27,
    ) -> list[tuple[bytes, int, int, int, float, bool, int]]:
        """Pre-serialize `ImuNavCmd` list into wire-ready `ipc_batch_raw` packet tuples.

        Eliminates host Python struct-packing overhead during timed FTRT ensemble rollouts.
        Each tuple is `(blob, sub_len, pkt_flags, base_step_id, dt_s, is_trigger_and_emit, chunk_len)`.
        """
        if not cmds:
            return []
        ring_max = max(1, min(IMU_NAV_BATCH_MAX_CMDS, int(ring_batch_size)))
        base_flags = IMU_BATCH_FLAG_FLUSH_AI if flush_ai else 0
        use_tail_rx = bool(last_only or sample_each_batch)
        pkts: list[tuple[bytes, int, int, int, float, bool, int]] = []
        idx = 0
        n_total = len(cmds)
        while idx < n_total:
            if cmds[idx].flags & IMU_CMD_FLAG_RESET:
                take = min(min(ring_max, 11), n_total - idx)
                chunk = cmds[idx : idx + take]
                use_compact = False
            else:
                take = min(ring_max, n_total - idx)
                chunk = cmds[idx : idx + take]
                for j in range(1, len(chunk)):
                    if chunk[j].flags & IMU_CMD_FLAG_RESET:
                        chunk = chunk[:j]
                        break
                use_compact = bool(allow_compact and _can_pack_compact_run(chunk))
                if not use_compact and len(chunk) > 11 and ring_max <= 27:
                    chunk = chunk[:11]

            idx += len(chunk)
            is_last_batch = idx >= n_total
            max_per_pkt = 27 if use_compact else 11
            off = 0
            while off < len(chunk):
                sub = chunk[off : off + max_per_pkt]
                is_trigger = (off + len(sub)) >= len(chunk)
                pkt_flags = base_flags | ((off & 0xFF) << IMU_BATCH_OFFSET_SHIFT)
                if use_compact:
                    pkt_flags |= IMU_BATCH_FLAG_COMPACT
                if not is_trigger:
                    pkt_flags |= IMU_BATCH_FLAG_STAGE_ONLY
                elif use_tail_rx:
                    pkt_flags |= IMU_BATCH_FLAG_LAST_ONLY
                blob = (
                    b"".join(pack_imu_compact_step(c) for c in sub)
                    if use_compact
                    else b"".join(pack_imu_nav_cmd(c) for c in sub)
                )
                emit = is_trigger and ((not last_only) or is_last_batch)
                pkts.append((blob, len(sub), pkt_flags, sub[0].step_id, sub[0].dt_s, emit, len(chunk)))
                off += len(sub)
        return pkts

    def execute_prepared_imu_batches(
        self,
        pkts: list[tuple[bytes, int, int, int, float, bool, int]],
        *,
        tail_only: bool = True,
        strict: bool = True,
        retries: int = 3,
    ) -> list[ImuNavMailbox]:
        """Execute pre-serialized `prepare_imu_batch_packets` over UDP and unpack mailboxes."""
        results: list[ImuNavMailbox] = []
        for blob, sub_len, pkt_flags, base_step_id, dt_s, emit, chunk_len in pkts:
            raw = self.ipc_batch_raw(
                blob, sub_len, flags=pkt_flags, base_step_id=base_step_id, dt_s=dt_s, retries=retries
            )
            if not emit:
                continue
            if tail_only:
                results.append(parse_imu_nav_mailbox(raw[:IMU_NAV_MAILBOX_BYTES], strict=strict))
            else:
                for k in range(chunk_len):
                    boff = k * IMU_NAV_MAILBOX_BYTES
                    results.append(parse_imu_nav_mailbox(raw[boff : boff + IMU_NAV_MAILBOX_BYTES], strict=strict))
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
