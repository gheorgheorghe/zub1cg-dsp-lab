#!/usr/bin/env python3
"""Host UDP client & live spectrum viewer for ZUBoard 1CG Stage 0 shell.

Supports --mock mode so you can verify plotting and spectrum analysis offline
before connecting the physical ZUBoard 1CG.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass, field
import math
import socket
import struct
from typing import Any, Sequence
import numpy as np

PL_CLK_HZ = 100_000_000.0
SAMPLES_PER_PKT = 256

# Stage 0 Register byte offsets (matching rtl/common/axil_regfile.sv)
REG_CTRL       = 0x00
REG_FREQ_WORD  = 0x04
REG_PKT_LEN    = 0x08
REG_PHASE_OFF  = 0x0C
REG_STATUS     = 0x30
REG_SAMPLE_CNT = 0x34
REG_VERSION    = 0x38

# Stage 2 Radar Register byte offsets (matching rtl/radar_rf/radar_rf_axis_wrap.sv)
REG_RADAR_CTRL           = 0x00
REG_RADAR_CFAR_CFG       = 0x04
REG_RADAR_CFAR_MIN_POW   = 0x08
REG_RADAR_ECHO_NOISE_CFG = 0x0C
REG_RADAR_ECHO_CLUT_TGT  = 0x10
REG_RADAR_TGT0_PHASE_R   = 0x14
REG_RADAR_TGT0_PHASE_D   = 0x18
REG_RADAR_TGT0_AMP       = 0x1C
REG_RADAR_TGT1_PHASE_R   = 0x20
REG_RADAR_TGT1_PHASE_D   = 0x24
REG_RADAR_TGT1_AMP       = 0x28
REG_RADAR_TGT2_PHASE_R   = 0x2C
REG_RADAR_TGT2_PHASE_D   = 0x30
REG_RADAR_TGT2_AMP       = 0x34
REG_RADAR_TGT3_PHASE_R   = 0x38
REG_RADAR_TGT3_PHASE_D   = 0x3C
REG_RADAR_TGT3_AMP       = 0x40
REG_RADAR_ECHO_SEED      = 0x44
REG_RADAR_STATUS         = 0x80
REG_RADAR_CPI_COUNT      = 0x84
REG_RADAR_ECHO_CPI_COUNT = 0x88
REG_RADAR_GRID_INFO      = 0x8C
REG_RADAR_DET_FIFO_META  = 0x90
REG_RADAR_DET_FIFO_POW   = 0x94
REG_RADAR_DET_FIFO_NOISE = 0x98
REG_RADAR_DET_FIFO_POP   = 0x9C
REG_RADAR_SCRATCH        = 0xE8
REG_RADAR_VERSION        = 0xEC

STAGE2_VERSION = 0x5A550201

# Stage 2 CTRL (0x00) bitmasks
RADAR_CTRL_SRC_SEL      = 1 << 0
RADAR_CTRL_ECHO_CONT    = 1 << 1
RADAR_CTRL_ECHO_START   = 1 << 2
RADAR_CTRL_DMA_SPARSE   = 1 << 3
RADAR_CTRL_SOFT_RESET   = 1 << 4
RADAR_CTRL_DET_FIFO_CLR = 1 << 5
RADAR_CTRL_WIN_RANGE    = 1 << 6
RADAR_CTRL_WIN_DOPPLER  = 1 << 7
RADAR_CTRL_MTI_EN       = 1 << 8

RADAR_CFAR_MODE_CA      = 0  # Cell-Averaging (all 54 ref cells)
RADAR_CFAR_MODE_GO      = 1  # Greatest-Of 3 sectors (clutter-edge FA suppression)
RADAR_CFAR_MODE_SO      = 2  # Smallest-Of 3 sectors (multi-target masking immunity)
RADAR_CFAR_MODE_OS_MED  = 3  # 3-Sector Ordered-Statistic Median
RADAR_CFAR_MODE_NAMES   = {0: "CA", 1: "GO", 2: "SO", 3: "OS-MED"}

# Stage 2 STATUS (0x80) bitmasks
RADAR_STATUS_ECHO_BUSY    = 1 << 0
RADAR_STATUS_RDM_BUSY     = 1 << 1
RADAR_STATUS_DET_EMPTY    = 1 << 2
RADAR_STATUS_DET_FULL     = 1 << 3
RADAR_STATUS_DET_OVERFLOW = 1 << 4
RADAR_STATUS_AXIS_TX_OVF  = 1 << 5

# UDP Command & Response opcodes (Port 5000, little-endian uint32)
CMD_REG_READ    = 0x01
CMD_REG_WRITE   = 0x02
CMD_DMA_CAP     = 0x03
CMD_DMA_TX_LOAD = 0x04
CMD_DMA_STREAM  = 0x05
CMD_TRACK_READ  = 0x06
CMD_DMA_RESEND  = 0x07  # re-stream lost chunks of last DMA frame (no new CPI)
CMD_IMM_READ    = 0x08  # read 192-byte bare-metal R5F IMM-CV/CA mailbox extension

RSP_REG_READ    = 0x81
RSP_REG_WRITE   = 0x82
RSP_DMA_CAP     = 0x83
RSP_DMA_TX_LOAD = 0x84
RSP_DMA_STREAM  = 0x85
RSP_TRACK_READ  = 0x86
RSP_IMM_READ    = 0x88

# Stage 2 Shared DDR4 Track Telemetry Mailbox ABI (sw/common/radar_track_mailbox.h)
RADAR_TRACK_MAILBOX_ADDR    = 0x3FE00000
RADAR_TRACK_MAILBOX_MAGIC   = 0x52445254  # 'RDRT'
RADAR_TRACK_MAILBOX_VERSION = 0x00020001
RADAR_MAX_TRACKS            = 8
RADAR_TRACK_SLOT_BYTES      = 64
RADAR_TRACK_MAILBOX_BYTES   = 640

RADAR_IMM_MAILBOX_ADDR      = 0x3FE00280
RADAR_IMM_MAILBOX_MAGIC     = 0x494D4D32  # 'IMM2'
RADAR_IMM_SLOT_BYTES        = 20
RADAR_IMM_MAILBOX_BYTES     = 192

RADAR_TRK_FREE      = 0
RADAR_TRK_TENTATIVE = 1
RADAR_TRK_CONFIRMED = 2
RADAR_TRK_COASTING  = 3

RADAR_TRK_STATUS_NAMES = {
    RADAR_TRK_FREE: "FREE",
    RADAR_TRK_TENTATIVE: "TENTATIVE",
    RADAR_TRK_CONFIRMED: "CONFIRMED",
    RADAR_TRK_COASTING: "COASTING",
}

_MB_HDR_FMT   = "<16I"             # 64 bytes (0x000..0x03F)
_MB_SLOT_FMT  = "<IBBBB10fHHhhii"  # 64 bytes (0x00..0x3F per track)
_MB_TAIL_FMT  = "<16I"             # 64 bytes (0x240..0x27F)
_IMM_HDR_FMT  = "<4I"              # 16 bytes (0x00..0x0F)
_IMM_SLOT_FMT = "<I4f"             # 20 bytes (per track)
_IMM_TAIL_FMT = "<4I"              # 16 bytes (0xB0..0xBF)

assert struct.calcsize(_MB_HDR_FMT) == 64
assert struct.calcsize(_MB_SLOT_FMT) == RADAR_TRACK_SLOT_BYTES
assert struct.calcsize(_MB_TAIL_FMT) == 64
assert struct.calcsize(_IMM_HDR_FMT) + RADAR_MAX_TRACKS * struct.calcsize(_IMM_SLOT_FMT) + struct.calcsize(_IMM_TAIL_FMT) == RADAR_IMM_MAILBOX_BYTES


@dataclass
class RadarTrackSlot:
    """Single 64-byte track slot matching `radar_track_slot_t` in radar_track_mailbox.h."""

    track_id: int = 0
    status: int = RADAR_TRK_FREE
    hits: int = 0
    misses: int = 0
    age: int = 0
    range_m: float = 0.0
    vel_mps: float = 0.0
    ref_range_m: float = 0.0
    ref_vel_mps: float = 0.0
    meas_range_m: float = 0.0
    meas_vel_mps: float = 0.0
    snr_db: float = 0.0
    innov_norm: float = 0.0
    k_gain_r: float = 0.0
    k_gain_v: float = 0.0
    last_range_bin: int = 0
    last_doppler_bin: int = 0
    k_los_r_q12: int = 0
    k_los_v_q12: int = 0
    range_q10: int = 0
    vel_q10: int = 0

    @property
    def status_name(self) -> str:
        return RADAR_TRK_STATUS_NAMES.get(self.status, f"UNKNOWN({self.status})")

    @property
    def is_active(self) -> bool:
        return self.status != RADAR_TRK_FREE and self.track_id != 0

    @property
    def is_confirmed(self) -> bool:
        return self.status in (RADAR_TRK_CONFIRMED, RADAR_TRK_COASTING) and self.track_id != 0


@dataclass
class RadarTrackMailbox:
    """Full 640-byte shared DDR4 mailbox matching `radar_track_mailbox_t`."""

    magic: int = RADAR_TRACK_MAILBOX_MAGIC
    version: int = RADAR_TRACK_MAILBOX_VERSION
    seq_begin: int = 0
    cpi_count: int = 0
    grid_info: int = (256 << 16) | 64
    pl_status: int = RADAR_STATUS_DET_EMPTY
    det_raw_count: int = 0
    det_clust_count: int = 0
    num_active: int = 0
    num_confirmed: int = 0
    knet_step_us: int = 0
    cpi_exec_us: int = 0
    max_cpi_exec_us: int = 0
    knet_step_ticks: int = 0
    total_cpi_proc: int = 0
    reserved_hdr: int = 0
    tracks: list[RadarTrackSlot] = field(
        default_factory=lambda: [RadarTrackSlot() for _ in range(RADAR_MAX_TRACKS)]
    )
    seq_end: int = 0
    cpi_dropped: int = 0
    fifo_overflows: int = 0
    knet_calls: int = 0
    reserved_tail: tuple[int, ...] = (0,) * 12

    @property
    def n_range(self) -> int:
        return (self.grid_info >> 16) & 0xFFFF

    @property
    def m_pulses(self) -> int:
        return self.grid_info & 0xFFFF

    @property
    def active_tracks(self) -> list[RadarTrackSlot]:
        return [t for t in self.tracks if t.is_active]

    @property
    def confirmed_tracks(self) -> list[RadarTrackSlot]:
        return [t for t in self.tracks if t.is_confirmed]

    # Phase 2B `tbd_2p1d_0` hardware telemetry packed into `reserved_tail[0..7]`
    @property
    def tbd_flags(self) -> int:
        return int(self.reserved_tail[0]) if len(self.reserved_tail) > 0 else 0

    @property
    def tbd_present(self) -> bool:
        return bool(self.tbd_flags & 0x1)

    @property
    def tbd_busy(self) -> bool:
        return bool(self.tbd_flags & 0x2)

    @property
    def tbd_boot_ok(self) -> bool:
        return bool(self.tbd_flags & 0x4)

    @property
    def tbd_runs(self) -> int:
        return int(self.reserved_tail[1]) if len(self.reserved_tail) > 1 else 0

    @property
    def tbd_last_us(self) -> int:
        return int(self.reserved_tail[2]) if len(self.reserved_tail) > 2 else 0

    @property
    def tbd_max_us(self) -> int:
        return int(self.reserved_tail[3]) if len(self.reserved_tail) > 3 else 0

    @property
    def tbd_last_ticks(self) -> int:
        return int(self.reserved_tail[4]) if len(self.reserved_tail) > 4 else 0

    @property
    def tbd_peak_logit_q10(self) -> int:
        raw = int(self.reserved_tail[5]) if len(self.reserved_tail) > 5 else 0
        return raw - 0x100000000 if raw >= 0x80000000 else raw

    @property
    def tbd_peak_logit(self) -> float:
        return self.tbd_peak_logit_q10 / 1024.0

    @property
    def tbd_det_cells(self) -> int:
        packed = int(self.reserved_tail[6]) if len(self.reserved_tail) > 6 else 0
        return (packed >> 16) & 0xFFFF

    @property
    def tbd_peak_r64(self) -> int:
        packed = int(self.reserved_tail[6]) if len(self.reserved_tail) > 6 else 0
        return (packed >> 8) & 0xFF

    @property
    def tbd_peak_d64(self) -> int:
        packed = int(self.reserved_tail[6]) if len(self.reserved_tail) > 6 else 0
        return packed & 0xFF

    @property
    def tbd_last_cpi(self) -> int:
        return int(self.reserved_tail[7]) if len(self.reserved_tail) > 7 else 0

    @property
    def tbd_fused_count(self) -> int:
        return int(self.reserved_tail[8]) if len(self.reserved_tail) > 8 else 0

    @property
    def imm_step_ticks(self) -> int:
        return int(self.reserved_tail[9]) if len(self.reserved_tail) > 9 else 0

    @property
    def imm_step_us(self) -> float:
        return self.imm_step_ticks / 100.0  # 100 MHz TTC -> 10 ns/tick

    @property
    def cv_step_ticks(self) -> int:
        return int(self.reserved_tail[10]) if len(self.reserved_tail) > 10 else 0

    @property
    def cv_step_us(self) -> float:
        return self.cv_step_ticks / 100.0  # 100 MHz TTC -> 10 ns/tick

    @property
    def imm_calls(self) -> int:
        return int(self.reserved_tail[11]) if len(self.reserved_tail) > 11 else 0


@dataclass
class RadarImmSlot:
    """Single 20-byte bare-metal R5F IMM-CV/CA telemetry slot matching `radar_imm_slot_t`."""

    track_id: int = 0
    imm_range_m: float = 0.0
    imm_vel_mps: float = 0.0
    imm_accel_mps2: float = 0.0
    imm_p_ca: float = 0.5


@dataclass
class RadarImmMailbox:
    """192-byte shared DDR4 IMM-CV/CA telemetry extension matching `radar_imm_mailbox_t`."""

    magic: int = RADAR_IMM_MAILBOX_MAGIC
    seq_begin: int = 0
    cpi_count: int = 0
    num_active: int = 0
    slots: list[RadarImmSlot] = field(
        default_factory=lambda: [RadarImmSlot() for _ in range(RADAR_MAX_TRACKS)]
    )
    seq_end: int = 0
    imm_ticks: int = 0
    imm_calls: int = 0
    reserved: int = 0

    @property
    def by_track_id(self) -> dict[int, RadarImmSlot]:
        return {s.track_id: s for s in self.slots if s.track_id != 0}


def parse_imm_mailbox(payload: bytes, strict: bool = True) -> RadarImmMailbox:
    """Unpack and validate a 192-byte `radar_imm_mailbox_t` binary payload."""
    if len(payload) < RADAR_IMM_MAILBOX_BYTES:
        raise ValueError(
            f"IMM mailbox payload too short: got {len(payload)} bytes, expected {RADAR_IMM_MAILBOX_BYTES}"
        )
    magic, seq_begin, cpi_count, num_active = struct.unpack_from(_IMM_HDR_FMT, payload, 0)
    slots: list[RadarImmSlot] = []
    for idx in range(RADAR_MAX_TRACKS):
        off = 16 + idx * RADAR_IMM_SLOT_BYTES
        slots.append(RadarImmSlot(*struct.unpack_from(_IMM_SLOT_FMT, payload, off)))
    seq_end, imm_ticks, imm_calls, reserved = struct.unpack_from(_IMM_TAIL_FMT, payload, 16 + RADAR_MAX_TRACKS * RADAR_IMM_SLOT_BYTES)
    if strict:
        if magic != RADAR_IMM_MAILBOX_MAGIC:
            raise ValueError(f"Invalid IMM mailbox magic: 0x{magic:08X} (expected 0x{RADAR_IMM_MAILBOX_MAGIC:08X})")
        if seq_begin != seq_end or (seq_begin & 1) != 0:
            raise ValueError(f"Torn IMM mailbox seqlock: seq_begin={seq_begin}, seq_end={seq_end}")
    return RadarImmMailbox(
        magic=magic,
        seq_begin=seq_begin,
        cpi_count=cpi_count,
        num_active=num_active,
        slots=slots,
        seq_end=seq_end,
        imm_ticks=imm_ticks,
        imm_calls=imm_calls,
        reserved=reserved,
    )


def parse_track_mailbox(payload: bytes, strict: bool = True) -> RadarTrackMailbox:
    """Unpack and validate a 640-byte `radar_track_mailbox_t` binary payload."""
    if len(payload) < RADAR_TRACK_MAILBOX_BYTES:
        raise ValueError(
            f"Track mailbox payload too short: got {len(payload)} bytes, "
            f"expected {RADAR_TRACK_MAILBOX_BYTES}"
        )

    hdr = struct.unpack_from(_MB_HDR_FMT, payload, 0)
    magic = hdr[0]
    seq_begin = hdr[2]

    tracks: list[RadarTrackSlot] = []
    for idx in range(RADAR_MAX_TRACKS):
        off = 64 + idx * RADAR_TRACK_SLOT_BYTES
        vals = struct.unpack_from(_MB_SLOT_FMT, payload, off)
        tracks.append(RadarTrackSlot(*vals))

    tail = struct.unpack_from(_MB_TAIL_FMT, payload, 64 + RADAR_MAX_TRACKS * RADAR_TRACK_SLOT_BYTES)
    seq_end = tail[0]

    if strict:
        if magic != RADAR_TRACK_MAILBOX_MAGIC:
            raise ValueError(
                f"Invalid track mailbox magic: 0x{magic:08X} "
                f"(expected 0x{RADAR_TRACK_MAILBOX_MAGIC:08X})"
            )
        if seq_begin != seq_end:
            raise ValueError(
                f"Torn track mailbox seqlock: seq_begin={seq_begin} != seq_end={seq_end}"
            )
        if (seq_begin & 1) != 0:
            raise ValueError(
                f"Track mailbox seqlock odd (write in progress): seq_begin={seq_begin}"
            )

    return RadarTrackMailbox(
        magic=hdr[0],
        version=hdr[1],
        seq_begin=hdr[2],
        cpi_count=hdr[3],
        grid_info=hdr[4],
        pl_status=hdr[5],
        det_raw_count=hdr[6],
        det_clust_count=hdr[7],
        num_active=hdr[8],
        num_confirmed=hdr[9],
        knet_step_us=hdr[10],
        cpi_exec_us=hdr[11],
        max_cpi_exec_us=hdr[12],
        knet_step_ticks=hdr[13],
        total_cpi_proc=hdr[14],
        reserved_hdr=hdr[15],
        tracks=tracks,
        seq_end=tail[0],
        cpi_dropped=tail[1],
        fifo_overflows=tail[2],
        knet_calls=tail[3],
        reserved_tail=tuple(tail[4:16]),
    )


def pack_track_mailbox(mb: RadarTrackMailbox) -> bytes:
    """Serialize a `RadarTrackMailbox` into exact 640-byte little-endian C ABI bytes."""
    if len(mb.tracks) != RADAR_MAX_TRACKS:
        raise ValueError(f"Expected {RADAR_MAX_TRACKS} track slots, got {len(mb.tracks)}")
    tail_pad = list(mb.reserved_tail[:12])
    if len(tail_pad) < 12:
        tail_pad.extend([0] * (12 - len(tail_pad)))

    parts = [
        struct.pack(
            _MB_HDR_FMT,
            mb.magic & 0xFFFFFFFF,
            mb.version & 0xFFFFFFFF,
            mb.seq_begin & 0xFFFFFFFF,
            mb.cpi_count & 0xFFFFFFFF,
            mb.grid_info & 0xFFFFFFFF,
            mb.pl_status & 0xFFFFFFFF,
            mb.det_raw_count & 0xFFFFFFFF,
            mb.det_clust_count & 0xFFFFFFFF,
            mb.num_active & 0xFFFFFFFF,
            mb.num_confirmed & 0xFFFFFFFF,
            mb.knet_step_us & 0xFFFFFFFF,
            mb.cpi_exec_us & 0xFFFFFFFF,
            mb.max_cpi_exec_us & 0xFFFFFFFF,
            mb.knet_step_ticks & 0xFFFFFFFF,
            mb.total_cpi_proc & 0xFFFFFFFF,
            mb.reserved_hdr & 0xFFFFFFFF,
        )
    ]
    for s in mb.tracks:
        parts.append(
            struct.pack(
                _MB_SLOT_FMT,
                s.track_id & 0xFFFFFFFF,
                s.status & 0xFF,
                s.hits & 0xFF,
                s.misses & 0xFF,
                s.age & 0xFF,
                float(s.range_m),
                float(s.vel_mps),
                float(s.ref_range_m),
                float(s.ref_vel_mps),
                float(s.meas_range_m),
                float(s.meas_vel_mps),
                float(s.snr_db),
                float(s.innov_norm),
                float(s.k_gain_r),
                float(s.k_gain_v),
                s.last_range_bin & 0xFFFF,
                s.last_doppler_bin & 0xFFFF,
                max(-32768, min(32767, int(s.k_los_r_q12))),
                max(-32768, min(32767, int(s.k_los_v_q12))),
                int(s.range_q10),
                int(s.vel_q10),
            )
        )
    parts.append(
        struct.pack(
            _MB_TAIL_FMT,
            mb.seq_end & 0xFFFFFFFF,
            mb.cpi_dropped & 0xFFFFFFFF,
            mb.fifo_overflows & 0xFFFFFFFF,
            mb.knet_calls & 0xFFFFFFFF,
            *(x & 0xFFFFFFFF for x in tail_pad),
        )
    )
    blob = b"".join(parts)
    assert len(blob) == RADAR_TRACK_MAILBOX_BYTES
    return blob


def _bin_to_phase_inc_u32(bin_idx: float, n_points: int) -> int:
    turns = float(bin_idx) / float(n_points)
    return int(round(turns * (1 << 32))) & 0xFFFFFFFF


# Compatibility aliases for Stage 2 register offsets
STAGE2_CTRL           = REG_RADAR_CTRL
STAGE2_CFAR_CFG       = REG_RADAR_CFAR_CFG
STAGE2_CFAR_MIN_POW   = REG_RADAR_CFAR_MIN_POW
STAGE2_ECHO_NOISE_CFG = REG_RADAR_ECHO_NOISE_CFG
STAGE2_ECHO_CLUT_TGT  = REG_RADAR_ECHO_CLUT_TGT
STAGE2_TGT0_PHASE_R   = REG_RADAR_TGT0_PHASE_R
STAGE2_TGT0_PHASE_D   = REG_RADAR_TGT0_PHASE_D
STAGE2_TGT0_AMP       = REG_RADAR_TGT0_AMP
STAGE2_TGT1_PHASE_R   = REG_RADAR_TGT1_PHASE_R
STAGE2_TGT1_PHASE_D   = REG_RADAR_TGT1_PHASE_D
STAGE2_TGT1_AMP       = REG_RADAR_TGT1_AMP
STAGE2_TGT2_PHASE_R   = REG_RADAR_TGT2_PHASE_R
STAGE2_TGT2_PHASE_D   = REG_RADAR_TGT2_PHASE_D
STAGE2_TGT2_AMP       = REG_RADAR_TGT2_AMP
STAGE2_TGT3_PHASE_R   = REG_RADAR_TGT3_PHASE_R
STAGE2_TGT3_PHASE_D   = REG_RADAR_TGT3_PHASE_D
STAGE2_TGT3_AMP       = REG_RADAR_TGT3_AMP
STAGE2_ECHO_SEED      = REG_RADAR_ECHO_SEED
STAGE2_STATUS         = REG_RADAR_STATUS
STAGE2_CPI_COUNT      = REG_RADAR_CPI_COUNT
STAGE2_ECHO_CPI_COUNT = REG_RADAR_ECHO_CPI_COUNT
STAGE2_GRID_INFO      = REG_RADAR_GRID_INFO
STAGE2_DET_FIFO_META  = REG_RADAR_DET_FIFO_META
STAGE2_DET_FIFO_POW   = REG_RADAR_DET_FIFO_POW
STAGE2_DET_FIFO_NOISE = REG_RADAR_DET_FIFO_NOISE
STAGE2_DET_FIFO_POP   = REG_RADAR_DET_FIFO_POP
STAGE2_SCRATCH        = REG_RADAR_SCRATCH
STAGE2_VERSION_REG    = REG_RADAR_VERSION
STAGE2_EXPECTED_VERSION = STAGE2_VERSION


def unpack_radar_track_mailbox(raw_bytes: bytes, *, verify_seqlock: bool = True) -> dict[str, Any]:
    """Dict-returning compatibility wrapper around `parse_track_mailbox`."""
    mb = parse_track_mailbox(raw_bytes, strict=verify_seqlock)
    tracks_dicts = []
    for idx, t in enumerate(mb.tracks):
        tracks_dicts.append(
            {
                "slot_idx": idx,
                "track_id": t.track_id,
                "status": t.status,
                "status_name": t.status_name,
                "hits": t.hits,
                "misses": t.misses,
                "age": t.age,
                "range_m": t.range_m,
                "vel_mps": t.vel_mps,
                "ref_range_m": t.ref_range_m,
                "ref_vel_mps": t.ref_vel_mps,
                "meas_range_m": t.meas_range_m,
                "meas_vel_mps": t.meas_vel_mps,
                "snr_db": t.snr_db,
                "innov_norm": t.innov_norm,
                "k_gain_r": t.k_gain_r,
                "k_gain_v": t.k_gain_v,
                "last_range_bin": t.last_range_bin,
                "last_doppler_bin": t.last_doppler_bin,
                "k_los_r_q12": t.k_los_r_q12,
                "k_los_v_q12": t.k_los_v_q12,
                "range_q10": t.range_q10,
                "vel_q10": t.vel_q10,
            }
        )
    return {
        "magic": mb.magic,
        "version": mb.version,
        "seq_begin": mb.seq_begin,
        "seq_end": mb.seq_end,
        "seqlock_valid": (mb.seq_begin == mb.seq_end) and ((mb.seq_begin & 1) == 0),
        "cpi_count": mb.cpi_count,
        "grid_info": mb.grid_info,
        "n_range": mb.n_range,
        "m_pulses": mb.m_pulses,
        "pl_status": mb.pl_status,
        "det_raw_count": mb.det_raw_count,
        "det_clust_count": mb.det_clust_count,
        "num_active": mb.num_active,
        "num_confirmed": mb.num_confirmed,
        "knet_step_us": mb.knet_step_us,
        "cpi_exec_us": mb.cpi_exec_us,
        "max_cpi_exec_us": mb.max_cpi_exec_us,
        "knet_step_ticks": mb.knet_step_ticks,
        "total_cpi_proc": mb.total_cpi_proc,
        "reserved_hdr": mb.reserved_hdr,
        "tracks": tracks_dicts,
        "active_tracks": [t for t in tracks_dicts if t["status"] != RADAR_TRK_FREE],
        "cpi_dropped": mb.cpi_dropped,
        "fifo_overflows": mb.fifo_overflows,
        "knet_calls": mb.knet_calls,
        "reserved_tail": list(mb.reserved_tail),
    }


def make_empty_radar_track_mailbox(
    n_range: int = 256,
    m_pulses: int = 64,
    seq_even: int = 2,
    cpi_count: int = 0,
) -> bytes:
    """Build a valid 640-byte empty `radar_track_mailbox_t` payload (for --mock & tests)."""
    seq = int(seq_even) & ~1
    mb = RadarTrackMailbox(
        magic=RADAR_TRACK_MAILBOX_MAGIC,
        version=RADAR_TRACK_MAILBOX_VERSION,
        seq_begin=seq,
        cpi_count=cpi_count,
        grid_info=((n_range & 0xFFFF) << 16) | (m_pulses & 0xFFFF),
        pl_status=RADAR_STATUS_DET_EMPTY,
        total_cpi_proc=cpi_count,
        seq_end=seq,
    )
    return pack_track_mailbox(mb)


class ZUBoardClient:
    def __init__(self, host: str = "192.168.1.10", port: int = 5000, timeout: float = 2.0, mock: bool = False):
        self.host = host
        self.port = port
        self.timeout = float(timeout)
        self.mock = mock
        self.rdm_capture_retries = 0
        self._mock_regs = {
            REG_CTRL: 0x01,
            REG_FREQ_WORD: round(16_000.0 / PL_CLK_HZ * (2**32)),
            REG_PKT_LEN: 1024,
            REG_PHASE_OFF: 0,
            REG_STATUS: 0x03,
            REG_SAMPLE_CNT: 0,
            REG_VERSION: 0x5A550001,
            # Stage 2 Radar read-only registers (non-overlapping offsets 0x80..0xEC)
            REG_RADAR_STATUS: RADAR_STATUS_DET_EMPTY,
            REG_RADAR_CPI_COUNT: 0,
            REG_RADAR_ECHO_CPI_COUNT: 0,
            REG_RADAR_GRID_INFO: (256 << 16) | 64,
            REG_RADAR_VERSION: STAGE2_VERSION,
        }
        self._mock_stage2_mailbox: bytes | None = None
        self._mock_stage2_rdm: np.ndarray | None = None
        self._mock_cfar_fifo: list[dict[str, int]] = []
        self.sock = None
        if not mock:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            self.sock.settimeout(timeout)

    def _recv_expected(self, expected_rsp: int, bufsize: int = 2048, max_skip: int = 64) -> bytes:
        """Receive UDP datagram matching `expected_rsp`, discarding late stray DMA chunks."""
        assert self.sock is not None
        for _ in range(max_skip):
            data, _ = self.sock.recvfrom(bufsize)
            if len(data) >= 4:
                (rsp,) = struct.unpack("<I", data[:4])
                if rsp == expected_rsp:
                    return data
                if rsp in (RSP_DMA_CAP, RSP_DMA_STREAM):
                    continue  # discard late duplicate/stray DMA chunk from prior capture
                return data
        raise TimeoutError(f"Did not receive expected UDP response 0x{expected_rsp:02x} after skipping {max_skip} packets")

    def reg_read(self, offset: int) -> int:
        if self.mock:
            return self._mock_regs.get(offset, 0)
        assert self.sock is not None
        self.sock.sendto(struct.pack("<II", CMD_REG_READ, offset), (self.host, self.port))
        data = self._recv_expected(RSP_REG_READ, bufsize=2048)
        rsp, val = struct.unpack("<II", data[:8])
        assert rsp == 0x81, f"Unexpected REG_READ response: 0x{rsp:02x}"
        return val

    def reg_write(self, offset: int, value: int) -> int:
        if self.mock:
            self._mock_regs[offset] = value & 0xFFFFFFFF
            return self._mock_regs[offset]
        assert self.sock is not None
        self.sock.sendto(struct.pack("<III", CMD_REG_WRITE, offset, value & 0xFFFFFFFF), (self.host, self.port))
        data = self._recv_expected(RSP_REG_WRITE, bufsize=2048)
        rsp, val = struct.unpack("<II", data[:8])
        assert rsp == 0x82, f"Unexpected REG_WRITE response: 0x{rsp:02x}"
        return val

    def set_nco_freq(self, freq_hz: float, clk_hz: float = PL_CLK_HZ) -> int:
        ftw = round((freq_hz / clk_hz) * (2**32)) & 0xFFFFFFFF
        return self.reg_write(REG_FREQ_WORD, ftw)

    def capture_iq(self, n_samples: int) -> np.ndarray:
        """Capture `n_samples` packed Q1.15 {sin, cos} samples from AXI-DMA S2MM."""
        if self.mock:
            ftw = self._mock_regs[REG_FREQ_WORD]
            phases = ((np.arange(n_samples, dtype=np.uint64) * ftw) & 0xFFFFFFFF) / (2**32) * 2.0 * np.pi
            iq = np.round(32760.0 * np.cos(phases)) + 1j * np.round(32760.0 * np.sin(phases))
            self._mock_regs[REG_SAMPLE_CNT] += n_samples
            return iq

        assert self.sock is not None
        self.sock.sendto(struct.pack("<II", CMD_DMA_CAP, n_samples), (self.host, self.port))
        expected_pkts = math.ceil(n_samples / SAMPLES_PER_PKT)
        chunks: dict[int, bytes] = {}
        for _ in range(expected_pkts):
            data, _ = self.sock.recvfrom(2048)
            rsp, seq = struct.unpack("<II", data[:8])
            assert rsp == 0x83, f"Unexpected DMA_CAP response: 0x{rsp:02x}"
            chunks[seq] = data[8:]

        raw = b"".join(chunks[i] for i in range(expected_pkts))
        words = np.frombuffer(raw[: n_samples * 4], dtype="<i2").reshape(-1, 2)
        return words[:, 0].astype(np.float64) + 1j * words[:, 1].astype(np.float64)

    def capture_words(self, n_words: int) -> np.ndarray:
        """Capture `n_words` signed 32-bit telemetry words from AXI-DMA S2MM (8- or 24-word frames)."""
        if self.mock:
            return np.zeros(n_words, dtype=np.int32)

        assert self.sock is not None
        self.sock.sendto(struct.pack("<II", CMD_DMA_CAP, n_words), (self.host, self.port))
        expected_pkts = math.ceil(n_words / SAMPLES_PER_PKT)
        chunks: dict[int, bytes] = {}
        for _ in range(expected_pkts):
            data, _ = self.sock.recvfrom(2048)
            rsp, seq = struct.unpack("<II", data[:8])
            assert rsp == 0x83, f"Unexpected DMA_CAP response: 0x{rsp:02x}"
            chunks[seq] = data[8:]

        raw = b"".join(chunks[i] for i in range(expected_pkts))
        return np.frombuffer(raw[: n_words * 4], dtype="<i4").copy()

    def dma_tx_load(self, words: np.ndarray) -> int:
        """Upload `uint32`/`int32` MM2S stimulus words into ZUBoard DDR4 `dma_tx_buf`."""
        arr = np.asarray(words, dtype="<u4").ravel()
        if self.mock:
            return int(arr.size)

        assert self.sock is not None
        total = int(arr.size)
        offset = 0
        while offset < total:
            chunk = arr[offset : offset + SAMPLES_PER_PKT]
            hdr = struct.pack("<III", CMD_DMA_TX_LOAD, offset, int(chunk.size))
            self.sock.sendto(hdr + chunk.tobytes(), (self.host, self.port))
            while True:
                data, _ = self.sock.recvfrom(2048)
                rsp, next_off = struct.unpack("<II", data[:8])
                if rsp == 0x84:
                    break
            offset = next_off
        return offset

    def dma_stream(self, tx_words: np.ndarray, rx_words: int) -> np.ndarray:
        """Bidirectional MM2S stimulus + S2MM capture (supports 3-axis Triad mode)."""
        arr = np.asarray(tx_words, dtype="<u4").ravel()
        if self.mock:
            return np.zeros(rx_words, dtype=np.int32)

        n_tx = self.dma_tx_load(arr) if arr.size > 0 else 0
        assert self.sock is not None
        expected_pkts = math.ceil(rx_words / SAMPLES_PER_PKT)
        for attempt in range(3):
            self.sock.sendto(struct.pack("<III", CMD_DMA_STREAM, n_tx, rx_words), (self.host, self.port))
            chunks: dict[int, bytes] = {}
            try:
                for _ in range(expected_pkts):
                    data, _ = self.sock.recvfrom(2048)
                    rsp, seq = struct.unpack("<II", data[:8])
                    assert rsp == 0x85, f"Unexpected DMA_STREAM response: 0x{rsp:02x}"
                    chunks[seq] = data[8:]
                raw = b"".join(chunks[i] for i in range(expected_pkts))
                return np.frombuffer(raw[: rx_words * 4], dtype="<i4").copy()
            except socket.timeout:
                if attempt == 2:
                    raise
                # Drain any stale packets before retrying the burst
                self.sock.settimeout(0.05)
                try:
                    while True:
                        self.sock.recvfrom(2048)
                except socket.timeout:
                    pass
                self.sock.settimeout(self.timeout)
        raise RuntimeError("unreachable")

    # -------------------------------------------------------------------------
    # Stage 2 Pulse-Doppler Radar & Cortex-R5F Split-KalmanNet Mailbox API
    # -------------------------------------------------------------------------
    def set_mock_track_mailbox(self, mailbox: RadarTrackMailbox | bytes) -> None:
        """Inject a 640-byte mailbox payload or `RadarTrackMailbox` for --mock mode."""
        if isinstance(mailbox, RadarTrackMailbox):
            self._mock_stage2_mailbox = pack_track_mailbox(mailbox)
        else:
            self._mock_stage2_mailbox = bytes(mailbox)

    def set_mock_radar_frame(
        self,
        rdm_power: np.ndarray,
        detections: Sequence[dict[str, int]] | None = None,
    ) -> None:
        """Inject a canonical `(N_RANGE, M_PULSES)` RDM & CFAR FIFO entries for --mock mode."""
        arr = np.asarray(rdm_power, dtype=np.uint32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D RDM array, got shape {arr.shape}")
        n_r, m_p = arr.shape
        self._mock_stage2_rdm = arr.copy()
        self._mock_regs[REG_RADAR_GRID_INFO] = ((n_r & 0xFFFF) << 16) | (m_p & 0xFFFF)
        if detections is not None:
            self._mock_cfar_fifo = [dict(d) for d in detections]
            n_det = len(self._mock_cfar_fifo)
            st = (n_det << 16) | ((n_det & 0xFF) << 8)
            if n_det == 0:
                st |= RADAR_STATUS_DET_EMPTY
            self._mock_regs[REG_RADAR_STATUS] = st

    def read_stage2_grid_info(self) -> tuple[int, int]:
        """Return `(n_range, m_pulses)` from Stage 2 `REG_RADAR_GRID_INFO (0x8C)`."""
        info = self.reg_read(REG_RADAR_GRID_INFO)
        n_range = (info >> 16) & 0xFFFF
        m_pulses = info & 0xFFFF
        if n_range == 0 or m_pulses == 0:
            return 256, 64
        return int(n_range), int(m_pulses)

    def _read_radar_mailbox_raw(self, retries: int = 3) -> bytes:
        if self.mock:
            if self._mock_stage2_mailbox is not None:
                return self._mock_stage2_mailbox
            n_r, m_p = self.read_stage2_grid_info()
            return make_empty_radar_track_mailbox(
                n_range=n_r,
                m_pulses=m_p,
                seq_even=2,
                cpi_count=self._mock_regs.get(REG_RADAR_CPI_COUNT, 0),
            )

        assert self.sock is not None
        last_err: Exception | None = None
        for _ in range(max(1, retries)):
            self.sock.sendto(struct.pack("<II", CMD_TRACK_READ, 0), (self.host, self.port))
            data = self._recv_expected(RSP_TRACK_READ, bufsize=2048)
            if len(data) < 8 + RADAR_TRACK_MAILBOX_BYTES:
                last_err = ValueError(f"Short CMD_TRACK_READ packet: {len(data)} bytes")
                continue
            rsp, payload_len = struct.unpack("<II", data[:8])
            assert rsp == RSP_TRACK_READ, f"Unexpected TRACK_READ response: 0x{rsp:02x}"
            if payload_len != RADAR_TRACK_MAILBOX_BYTES:
                last_err = ValueError(
                    f"Unexpected TRACK_READ payload length: {payload_len} "
                    f"(expected {RADAR_TRACK_MAILBOX_BYTES})"
                )
                continue
            return data[8 : 8 + RADAR_TRACK_MAILBOX_BYTES]
        raise ValueError(
            f"Failed to obtain Stage 2 track mailbox packet after {retries} attempts: {last_err}"
        )

    def read_radar_tracks(self, retries: int = 3, strict: bool = True) -> RadarTrackMailbox:
        """Read & parse 640-byte shared DDR4 Track Telemetry Mailbox via UDP `CMD_TRACK_READ (0x06)`."""
        last_err: Exception | None = None
        for _ in range(max(1, retries)):
            raw = self._read_radar_mailbox_raw(retries=1)
            try:
                return parse_track_mailbox(raw, strict=strict)
            except ValueError as exc:
                last_err = exc
                if self.mock:
                    raise
        raise ValueError(
            f"Failed to obtain coherent Stage 2 track mailbox after {retries} attempts: {last_err}"
        )

    def set_mock_imm_mailbox(self, raw_payload: bytes) -> None:
        """Inject a 192-byte `radar_imm_mailbox_t` payload for offline `--mock` reads."""
        if len(raw_payload) != RADAR_IMM_MAILBOX_BYTES:
            raise ValueError(f"Expected {RADAR_IMM_MAILBOX_BYTES} bytes, got {len(raw_payload)}")
        self._mock_stage2_imm_mailbox = bytes(raw_payload)

    def read_radar_imm(self, retries: int = 3, strict: bool = True) -> RadarImmMailbox:
        """Read & parse 192-byte bare-metal R5F IMM-CV/CA extension via UDP `CMD_IMM_READ (0x08)`."""
        if self.mock:
            raw = getattr(self, "_mock_stage2_imm_mailbox", None)
            if raw is None:
                return RadarImmMailbox(seq_begin=2, seq_end=2)
            return parse_imm_mailbox(raw, strict=strict)

        assert self.sock is not None
        last_err: Exception | None = None
        for _ in range(max(1, retries)):
            self.sock.sendto(struct.pack("<II", CMD_IMM_READ, 0), (self.host, self.port))
            data = self._recv_expected(RSP_IMM_READ, bufsize=2048)
            if len(data) < 8 + RADAR_IMM_MAILBOX_BYTES:
                last_err = ValueError(f"Short CMD_IMM_READ packet: {len(data)} bytes")
                continue
            rsp, payload_len = struct.unpack("<II", data[:8])
            if rsp != RSP_IMM_READ or payload_len != RADAR_IMM_MAILBOX_BYTES:
                last_err = ValueError(f"Unexpected IMM_READ header: rsp=0x{rsp:02x}, len={payload_len}")
                continue
            try:
                return parse_imm_mailbox(data[8 : 8 + RADAR_IMM_MAILBOX_BYTES], strict=strict)
            except ValueError as exc:
                last_err = exc
        raise ValueError(
            f"Failed to obtain coherent Stage 2 IMM mailbox after {retries} attempts: {last_err}"
        )

    def read_stage2_tracks(self, retries: int = 3) -> dict[str, Any]:
        """Dict-returning compatibility alias for `read_radar_tracks()`."""
        last_err: Exception | None = None
        for _ in range(max(1, retries)):
            raw = self._read_radar_mailbox_raw(retries=1)
            try:
                return unpack_radar_track_mailbox(raw, verify_seqlock=True)
            except ValueError as exc:
                last_err = exc
                if self.mock:
                    raise
        raise ValueError(
            f"Failed to obtain coherent Stage 2 track mailbox after {retries} attempts: {last_err}"
        )

    def program_stage2_target(
        self,
        slot: int,
        phase_r_u32: int,
        phase_d_u32: int,
        amp_q15: int,
    ) -> None:
        """Program one internal PL echo-generator target slot (slot in 0..3)."""
        if not (0 <= slot <= 3):
            raise ValueError(f"Stage 2 target slot must be in 0..3, got {slot}")
        base = REG_RADAR_TGT0_PHASE_R + slot * 12
        self.reg_write(base + 0, phase_r_u32 & 0xFFFFFFFF)
        self.reg_write(base + 4, phase_d_u32 & 0xFFFFFFFF)
        self.reg_write(base + 8, amp_q15 & 0xFFFF)

    def configure_radar_targets(
        self,
        targets: Sequence[Any],
        *,
        n_range: int | None = None,
        m_pulses: int | None = None,
        noise_amp: int = 0,
        noise_shift: int = 0,
        clutter_amp: int = 0,
        cfar_alpha_q8: int = 0x0C00,
        cfar_min_pow: int = 256,
        cfar_nms_en: bool = True,
        cfar_mode: int = 0,
        prng_seed: int | None = None,
        win_range_en: bool = True,
        win_doppler_en: bool = True,
        mti_en: bool = False,
        continuous: bool = False,
        dma_sparse: bool = False,
        src_sel: int = 0,
        soft_reset: bool = False,
    ) -> int:
        """Configure up to 4 internal PL echo targets, CFAR parameters, noise/clutter & CTRL.

        Each target entry may be a `TargetSpec`-like object (`.range_bin`, `.doppler_bin`,
        `.amp_q15`, `.enable`) or a dict with keys `range_bin`, `doppler_bin`, `amp_q15`,
        optional `enable` (default True). Returns the final `REG_RADAR_CTRL` word written.
        """
        if len(targets) > 4:
            raise ValueError(f"Stage 2 PL echo_gen supports at most 4 targets, got {len(targets)}")
        if n_range is None or m_pulses is None:
            nr_hw, mp_hw = self.read_stage2_grid_info()
            n_range = nr_hw if n_range is None else int(n_range)
            m_pulses = mp_hw if m_pulses is None else int(m_pulses)

        if soft_reset:
            self.reg_write(REG_RADAR_CTRL, RADAR_CTRL_SOFT_RESET | RADAR_CTRL_DET_FIFO_CLR)

        cfar_cfg = (
            (int(cfar_alpha_q8) & 0xFFFF)
            | (0 if cfar_nms_en else (1 << 16))
            | ((int(cfar_mode) & 0x3) << 17)
        )
        self.reg_write(REG_RADAR_CFAR_CFG, cfar_cfg)
        self.reg_write(REG_RADAR_CFAR_MIN_POW, int(cfar_min_pow) & 0xFFFFFFFF)
        noise_cfg = (int(noise_amp) & 0xFFFF) | ((int(noise_shift) & 0xF) << 16)
        self.reg_write(REG_RADAR_ECHO_NOISE_CFG, noise_cfg)

        tgt_en_mask = 0
        for slot in range(4):
            if slot < len(targets):
                t = targets[slot]
                if isinstance(t, dict):
                    r_bin = float(t["range_bin"])
                    d_bin = float(t["doppler_bin"])
                    amp_q15 = int(t["amp_q15"])
                    enable = bool(t.get("enable", True))
                else:
                    r_bin = float(t.range_bin)
                    d_bin = float(t.doppler_bin)
                    amp_q15 = int(t.amp_q15)
                    enable = bool(getattr(t, "enable", True))
                phase_r = _bin_to_phase_inc_u32(r_bin, n_range)
                phase_d = _bin_to_phase_inc_u32(d_bin, m_pulses)
                self.program_stage2_target(slot, phase_r, phase_d, amp_q15)
                if enable and amp_q15 > 0:
                    tgt_en_mask |= 1 << slot
            else:
                self.program_stage2_target(slot, 0, 0, 0)

        clut_tgt = (int(clutter_amp) & 0xFFFF) | ((tgt_en_mask & 0xF) << 16)
        self.reg_write(REG_RADAR_ECHO_CLUT_TGT, clut_tgt)

        if prng_seed is not None:
            self.reg_write(REG_RADAR_ECHO_SEED, int(prng_seed) & 0xFFFFFFFF)

        ctrl = (
            (RADAR_CTRL_SRC_SEL if src_sel else 0)
            | (RADAR_CTRL_ECHO_CONT if continuous else 0)
            | (RADAR_CTRL_DMA_SPARSE if dma_sparse else 0)
            | (RADAR_CTRL_WIN_RANGE if win_range_en else 0)
            | (RADAR_CTRL_WIN_DOPPLER if win_doppler_en else 0)
            | (RADAR_CTRL_MTI_EN if mti_en else 0)
        )
        return self.reg_write(REG_RADAR_CTRL, ctrl)

    def set_r5f_scenario_override(self, dt_s: float | None, mti_notch_mps: float = 0.0) -> int:
        """Program the R5F tracker dt / MTI-notch override through PL SCRATCH (0xE8).

        Layout: [31:24]=0xA5 magic, [23:16]=notch in 0.1 m/s (0 = MTI off), [15:0]=dt in ms.
        Pass `dt_s=None` to clear the override (firmware reverts to wall-clock dt + boot notch).
        Pass `dt_s=0` to keep the firmware's wall-clock dt but still force the MTI notch.
        """
        if dt_s is None:
            val = 0
        else:
            dt_ms = max(0, min(0xFFFF, int(round(float(dt_s) * 1e3))))
            notch = max(0, min(0xFF, int(round(float(mti_notch_mps) * 10.0))))
            val = (0xA5 << 24) | (notch << 16) | dt_ms
        if self.mock:
            self._mock_regs[REG_RADAR_SCRATCH] = val
            return val
        return self.reg_write(REG_RADAR_SCRATCH, val)

    def capture_radar_rdm(
        self,
        n_range: int | None = None,
        m_pulses: int | None = None,
        max_retries: int = 3,
    ) -> np.ndarray:
        """Capture one full Stage 2 Radar RDM power frame as uint32 array `(N_RANGE, M_PULSES)`.

        Canonical axis orientation: row `0..N_RANGE-1` = Range (ascending bottom-to-top),
        column `0..M_PULSES-1` = raw FFT Doppler bin (`0..M-1`).
        """
        if n_range is None or m_pulses is None:
            nr_hw, mp_hw = self.read_stage2_grid_info()
            n_range = nr_hw if n_range is None else int(n_range)
            m_pulses = mp_hw if m_pulses is None else int(m_pulses)
        n_words = int(n_range) * int(m_pulses)

        if self.mock:
            cpi_next = self._mock_regs.get(REG_RADAR_CPI_COUNT, 0) + 1
            self._mock_regs[REG_RADAR_CPI_COUNT] = cpi_next
            self._mock_regs[REG_RADAR_ECHO_CPI_COUNT] = cpi_next
            if self._mock_stage2_rdm is not None and self._mock_stage2_rdm.shape == (n_range, m_pulses):
                return self._mock_stage2_rdm.astype(np.uint32, copy=True)
            rng = np.random.default_rng(cpi_next + 0x5A55)
            rdm = rng.integers(8, 64, size=(n_range, m_pulses), dtype=np.uint32)
            rdm[min(64, n_range - 1), min(10, m_pulses - 1)] = 420_000
            return rdm

        assert self.sock is not None
        expected_pkts = math.ceil(n_words / SAMPLES_PER_PKT)
        chunks: dict[int, bytes] = {}

        def _collect() -> None:
            # Gather datagrams until complete or socket timeout; ignore stale/out-of-range replies.
            try:
                while len(chunks) < expected_pkts:
                    data, _ = self.sock.recvfrom(2048)
                    rsp, seq = struct.unpack("<II", data[:8])
                    if rsp == RSP_DMA_CAP and seq < expected_pkts:
                        chunks[seq] = data[8:]
            except (TimeoutError, socket.timeout):
                pass

        # CMD_DMA_CAP fires exactly ONE new CPI (W1P echo_start). Never re-issue it to recover
        # losses: that would advance the echo generator and add an R5F tracker step.
        self.sock.sendto(struct.pack("<II", CMD_DMA_CAP, n_words), (self.host, self.port))
        _collect()
        for _ in range(max(0, int(max_retries))):
            missing = [s for s in range(expected_pkts) if s not in chunks]
            if not missing:
                break
            self.rdm_capture_retries += 1
            # CMD_DMA_RESEND re-streams contiguous runs of lost chunks from the A53 DMA buffer.
            runs: list[tuple[int, int]] = []
            for s in missing:
                if runs and s == runs[-1][0] + runs[-1][1]:
                    runs[-1] = (runs[-1][0], runs[-1][1] + 1)
                else:
                    runs.append((s, 1))
            for first, cnt in runs:
                self.sock.sendto(
                    struct.pack("<IIII", CMD_DMA_RESEND, n_words, first, cnt), (self.host, self.port)
                )
            _collect()

        if len(chunks) < expected_pkts:
            raise TimeoutError(
                f"capture_radar_rdm: {len(chunks)}/{expected_pkts} UDP chunks after "
                f"{max(0, int(max_retries))} resend rounds"
            )
        raw = b"".join(chunks[i] for i in range(expected_pkts))
        words = np.frombuffer(raw[: n_words * 4], dtype="<u4").copy()
        return words.reshape(n_range, m_pulses)

    def capture_stage2_rdm(
        self,
        n_range: int | None = None,
        m_pulses: int | None = None,
    ) -> np.ndarray:
        """Compatibility alias for `capture_radar_rdm()`."""
        return self.capture_radar_rdm(n_range=n_range, m_pulses=m_pulses)

    def pop_cfar_mailbox(self, max_dets: int = 64) -> list[dict[str, int]]:
        """Drain up to `max_dets` raw 2D CA-CFAR detections from AXI-Lite FIFO (`0x90..0x9C`)."""
        if self.mock:
            dets = self._mock_cfar_fifo[:max_dets]
            self._mock_cfar_fifo = self._mock_cfar_fifo[max_dets:]
            rem = len(self._mock_cfar_fifo)
            st = (rem << 16) | ((rem & 0xFF) << 8)
            if rem == 0:
                st |= RADAR_STATUS_DET_EMPTY
            self._mock_regs[REG_RADAR_STATUS] = st
            return [dict(d) for d in dets]

        dets: list[dict[str, int]] = []
        for _ in range(max(0, int(max_dets))):
            st = self.reg_read(REG_RADAR_STATUS)
            if st & RADAR_STATUS_DET_EMPTY:
                break
            meta = self.reg_read(REG_RADAR_DET_FIFO_META)
            cut_power = self.reg_read(REG_RADAR_DET_FIFO_POW)
            noise_est = self.reg_read(REG_RADAR_DET_FIFO_NOISE)
            self.reg_write(REG_RADAR_DET_FIFO_POP, 1)
            dets.append(
                {
                    "cpi_id": (meta >> 24) & 0xFF,
                    "doppler_bin": (meta >> 12) & 0xFFF,
                    "range_bin": meta & 0xFFF,
                    "cut_power": int(cut_power),
                    "noise_est": int(noise_est),
                }
            )
        return dets

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None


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
    print(f"Captured {len(iq)} I/Q samples | Peak spectrum = {peak_mhz:.6f} MHz | Peak mag = {np.max(np.abs(iq)):.1f} LSB")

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
