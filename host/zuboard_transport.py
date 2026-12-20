#!/usr/bin/env python3
"""Low-level UDP transport for ZUBoard 1CG Cortex-A53 AXI-Lite / AXI-DMA / IPC bridge.

Shared across Stage 0 (NCO), Stage 1 (MEMS/IMU), Stage 2 (Pulse-Doppler Radar),
and Stage 3 (Click SPI IMU). Domain-specific register maps and mailbox decoders
live in `host/radar_client.py` and `host/imu_client.py`.
"""

from __future__ import annotations

import math
import socket
import struct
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

# Canonical PL AXI4-Lite multi-slot base offsets relative to 0x8000_0000
# (matching sw/common/ipc_seqlock.h & resolve_pl_reg_addr() in a53_net_bridge)
PL_SLOT_DMA      = 0x00000  # 0x8000_0000 AXI-DMA S_AXI_LITE
PL_SLOT_DSP      = 0x10000  # 0x8001_0000 Primary DSP slot (Stage 0/1/2)
PL_SLOT_TBD_CTRL = 0x20000  # 0x8002_0000 Stage 2 AI tbd_2p1d_0 CTRL
PL_SLOT_TBD_ARGS = 0x30000  # 0x8003_0000 Stage 2 AI tbd_2p1d_0 args
PL_SLOT_IMU_SPI  = 0x40000  # 0x8004_0000 Co-hostable sv_imu_spi_master

# Canonical non-overlapping Shared LPDDR4 IPC slot IDs (matching sw/common/ipc_seqlock.h)
IPC_SLOT_RADAR_TRACK = 0  # 0x3FE0_0000 (640 B, R5F -> A53)
IPC_SLOT_RADAR_IMM   = 1  # 0x3FE0_0280 (192 B, R5F -> A53)
IPC_SLOT_IMU_CMD     = 2  # 0x3FE0_1000 (128 B, A53 -> R5F)
IPC_SLOT_IMU_NAV     = 3  # 0x3FE0_1100 (256 B, R5F -> A53)

# UDP Command & Response opcodes (Port 5000, little-endian uint32)
CMD_REG_READ    = 0x01
CMD_REG_WRITE   = 0x02
CMD_DMA_CAP     = 0x03
CMD_DMA_TX_LOAD = 0x04
CMD_DMA_STREAM  = 0x05
CMD_TRACK_READ  = 0x06
CMD_DMA_RESEND  = 0x07  # re-stream lost chunks of last DMA frame (no new CPI)
CMD_IMM_READ    = 0x08  # read 192-byte bare-metal R5F IMM-CV/CA mailbox extension
CMD_IPC_READ        = 0x09  # generic seqlock IPC read:  [0x09, slot_id] -> [0x89, bytes, ...]
CMD_IPC_WRITE       = 0x0A  # generic seqlock IPC write: [0x0A, slot_id, bytes, ...] -> [0x8A, bytes]
CMD_REG_BATCH_WRITE = 0x0B  # batched AXI-Lite writes:   [0x0B, n_pairs, off0, val0, ...] -> [0x8B, n_written]
CMD_IPC_BATCH       = 0x0C  # FTRT batched R5F IPC:      [0x0C, n_cmds, flags, <n_cmds*128B>] -> [0x8C, seq, ...]

RSP_REG_READ        = 0x81
RSP_REG_WRITE       = 0x82
RSP_DMA_CAP         = 0x83
RSP_DMA_TX_LOAD     = 0x84
RSP_DMA_STREAM      = 0x85
RSP_TRACK_READ      = 0x86
RSP_IMM_READ        = 0x88
RSP_IPC_READ        = 0x89
RSP_IPC_WRITE       = 0x8A
RSP_REG_BATCH_WRITE = 0x8B
RSP_IPC_BATCH       = 0x8C

IMU_BATCH_FLAG_FLUSH_AI   = 1 << 0
IMU_BATCH_FLAG_LAST_ONLY  = 1 << 1
IMU_BATCH_FLAG_STAGE_ONLY = 1 << 2
IMU_BATCH_FLAG_COMPACT    = 1 << 3
IMU_BATCH_OFFSET_SHIFT    = 16
IMU_NAV_BATCH_MAX_CMDS    = 32


class ZUBoardTransport:
    """Reusable UDP transport over ZUBoard 1CG Cortex-A53 bridge (AXI-Lite, AXI-DMA, DDR4 IPC)."""

    def __init__(
        self,
        host: str = "192.168.1.10",
        port: int = 5000,
        timeout: float = 2.0,
        mock: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = float(timeout)
        self.mock = mock
        self.rdm_capture_retries = 0
        self.udp_retries = 0
        self._mock_regs: dict[int, int] = {
            REG_CTRL: 0x01,
            REG_FREQ_WORD: round(16_000.0 / PL_CLK_HZ * (2**32)),
            REG_PKT_LEN: 1024,
            REG_PHASE_OFF: 0,
            REG_STATUS: 0x03,
            REG_SAMPLE_CNT: 0,
            REG_VERSION: 0x5A550001,
        }
        self._mock_ipc_slots: dict[int, bytes] = {}
        self.sock: socket.socket | None = None
        if not mock:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            self.sock.settimeout(timeout)

    def __enter__(self) -> ZUBoardTransport:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @staticmethod
    def _encode_reg_offset(offset: int, slot: int | None = None) -> int:
        if slot is None:
            return int(offset)
        return (int(slot) & 0x000F0000) | (int(offset) & 0x0000FFFC)

    def _recv_expected(self, expected_rsp: int, bufsize: int = 2048, max_skip: int = 64) -> bytes:
        """Receive UDP datagram matching `expected_rsp`, discarding late stray packets."""
        assert self.sock is not None
        for _ in range(max_skip):
            data, _ = self.sock.recvfrom(bufsize)
            if len(data) >= 4:
                (rsp,) = struct.unpack("<I", data[:4])
                if rsp == expected_rsp:
                    return data
                if rsp in (
                    RSP_REG_READ, RSP_REG_WRITE, RSP_DMA_CAP, RSP_DMA_TX_LOAD,
                    RSP_DMA_STREAM, RSP_REG_BATCH_WRITE, RSP_IPC_BATCH,
                ):
                    continue  # discard late duplicate/stray response from prior op
                return data
        raise TimeoutError(
            f"Did not receive expected UDP response 0x{expected_rsp:02x} after skipping {max_skip} packets"
        )

    def _drain_rx(self) -> None:
        """Discard any late/stray UDP datagrams queued on the socket."""
        if self.sock is None:
            return
        old_t = self.sock.gettimeout()
        self.sock.settimeout(0.02)
        try:
            while True:
                self.sock.recvfrom(2048)
        except (TimeoutError, socket.timeout):
            pass
        finally:
            self.sock.settimeout(old_t)

    def reg_read(self, offset: int, *, slot: int | None = None, retries: int = 3) -> int:
        """Read 32-bit PL AXI-Lite register (default: primary DSP slot; pass `slot=PL_SLOT_*` for aux slots)."""
        addr = self._encode_reg_offset(offset, slot)
        if self.mock:
            return self._mock_regs.get(addr, 0)
        assert self.sock is not None
        pkt = struct.pack("<II", CMD_REG_READ, addr)
        op_timeout = min(self.timeout, 1.0)
        n_tries = max(1, int(retries))
        for attempt in range(n_tries):
            old_t = self.sock.gettimeout()
            try:
                self.sock.settimeout(op_timeout)
                self.sock.sendto(pkt, (self.host, self.port))
                data = self._recv_expected(RSP_REG_READ, bufsize=2048)
                rsp, val = struct.unpack("<II", data[:8])
                assert rsp == RSP_REG_READ, f"Unexpected REG_READ response: 0x{rsp:02x}"
                return val
            except (TimeoutError, socket.timeout):
                if attempt + 1 >= n_tries:
                    raise
                self.udp_retries += 1
                self._drain_rx()
            finally:
                self.sock.settimeout(old_t)
        raise RuntimeError("unreachable")

    def reg_write(self, offset: int, value: int, *, slot: int | None = None, retries: int = 3) -> int:
        """Write 32-bit PL AXI-Lite register and return readback value."""
        addr = self._encode_reg_offset(offset, slot)
        val_u32 = int(value) & 0xFFFFFFFF
        if self.mock:
            self._mock_regs[addr] = val_u32
            return val_u32
        assert self.sock is not None
        pkt = struct.pack("<III", CMD_REG_WRITE, addr, val_u32)
        op_timeout = min(self.timeout, 1.0)
        n_tries = max(1, int(retries))
        for attempt in range(n_tries):
            old_t = self.sock.gettimeout()
            try:
                self.sock.settimeout(op_timeout)
                self.sock.sendto(pkt, (self.host, self.port))
                data = self._recv_expected(RSP_REG_WRITE, bufsize=2048)
                rsp, val = struct.unpack("<II", data[:8])
                assert rsp == RSP_REG_WRITE, f"Unexpected REG_WRITE response: 0x{rsp:02x}"
                return val
            except (TimeoutError, socket.timeout):
                if attempt + 1 >= n_tries:
                    raise
                self.udp_retries += 1
                self._drain_rx()
            finally:
                self.sock.settimeout(old_t)
        raise RuntimeError("unreachable")

    def reg_batch_write(
        self,
        pairs: list[tuple[int, int]],
        *,
        slot: int | None = None,
        retries: int = 3,
    ) -> int:
        """Write multiple (offset, value) PL AXI-Lite registers in one UDP packet via `CMD_REG_BATCH_WRITE`."""
        if not pairs:
            return 0
        if self.mock:
            for off, val in pairs:
                self._mock_regs[self._encode_reg_offset(off, slot)] = int(val) & 0xFFFFFFFF
            return len(pairs)

        assert self.sock is not None
        total = 0
        max_per_pkt = 160
        op_timeout = min(self.timeout, 1.0)
        n_tries = max(1, int(retries))
        for i0 in range(0, len(pairs), max_per_pkt):
            chunk = pairs[i0 : i0 + max_per_pkt]
            words: list[int] = [CMD_REG_BATCH_WRITE, len(chunk)]
            for off, val in chunk:
                words.append(self._encode_reg_offset(off, slot))
                words.append(int(val) & 0xFFFFFFFF)
            pkt = struct.pack(f"<{len(words)}I", *words)
            for attempt in range(n_tries):
                old_t = self.sock.gettimeout()
                try:
                    self.sock.settimeout(op_timeout)
                    self.sock.sendto(pkt, (self.host, self.port))
                    data = self._recv_expected(RSP_REG_BATCH_WRITE, bufsize=2048)
                    rsp, n_wr = struct.unpack("<II", data[:8])
                    assert rsp == RSP_REG_BATCH_WRITE, f"Unexpected REG_BATCH_WRITE rsp: 0x{rsp:02x}"
                    total += int(n_wr)
                    break
                except (TimeoutError, socket.timeout):
                    if attempt + 1 >= n_tries:
                        raise
                    self.udp_retries += 1
                    self._drain_rx()
                finally:
                    self.sock.settimeout(old_t)
        return total

    def ipc_batch_raw(
        self,
        cmds_blob: bytes,
        n_cmds: int,
        *,
        flags: int = IMU_BATCH_FLAG_FLUSH_AI,
        base_step_id: int = 0,
        dt_s: float = 0.01,
        retries: int = 3,
    ) -> bytes:
        """Execute (or stage) IMU commands back-to-back on Cortex-R5F via `CMD_IPC_BATCH (0x0C)`.

        Supports up to 11 full 128-byte commands (1,420 B) or 27 bit-exact 52-byte compact
        commands (1,424 B) in a single non-fragmented UDP packet, and up to 32 commands in
        the DDR4 ring via `IMU_BATCH_FLAG_STAGE_ONLY | (cmd_offset << 16)`.
        """
        n = int(n_cmds)
        is_compact = bool(flags & IMU_BATCH_FLAG_COMPACT)
        is_stage = bool(flags & IMU_BATCH_FLAG_STAGE_ONLY)
        cmd_offset = (int(flags) >> IMU_BATCH_OFFSET_SHIFT) & 0xFF
        max_pkt = 27 if is_compact else 11
        if n <= 0 or n > max_pkt or (cmd_offset + n) > IMU_NAV_BATCH_MAX_CMDS:
            raise ValueError(
                f"ipc_batch_raw invalid batch size: n={n} (max_pkt={max_pkt}), offset={cmd_offset}"
            )
        total_cmds = cmd_offset + n
        if self.mock:
            if is_stage:
                return b""
            return b"\x00" * (256 if (flags & IMU_BATCH_FLAG_LAST_ONLY) else (256 * total_cmds))

        assert self.sock is not None
        if is_compact:
            dt_bits = struct.unpack("<I", struct.pack("<f", float(dt_s)))[0]
            hdr = struct.pack(
                "<5I",
                CMD_IPC_BATCH,
                n,
                int(flags) & 0xFFFFFFFF,
                int(base_step_id) & 0xFFFFFFFF,
                dt_bits,
            )
        else:
            hdr = struct.pack("<III", CMD_IPC_BATCH, n, int(flags) & 0xFFFFFFFF)
        pkt = hdr + bytes(cmds_blob)
        expected_pkts = (
            1
            if (is_stage or (flags & IMU_BATCH_FLAG_LAST_ONLY))
            else math.ceil(total_cmds / 5)
        )
        op_timeout = max(self.timeout, 2.5)
        n_tries = max(1, int(retries))
        for attempt in range(n_tries):
            old_t = self.sock.gettimeout()
            chunks: dict[int, bytes] = {}
            try:
                self.sock.settimeout(op_timeout)
                self.sock.sendto(pkt, (self.host, self.port))
                if is_stage:
                    data = self._recv_expected(RSP_IPC_BATCH, bufsize=2048)
                    rsp, ack_tot = struct.unpack("<II", data[:8])
                    if rsp != RSP_IPC_BATCH or ack_tot != total_cmds:
                        raise RuntimeError(
                            f"CMD_IPC_BATCH stage error: rsp=0x{rsp:02x} ack={ack_tot} != {total_cmds}"
                        )
                    return b""
                while len(chunks) < expected_pkts:
                    data = self._recv_expected(RSP_IPC_BATCH, bufsize=2048)
                    rsp, seq = struct.unpack("<II", data[:8])
                    if rsp != RSP_IPC_BATCH or seq >= 0xFFFFFFF0:
                        raise RuntimeError(f"CMD_IPC_BATCH error on A53/R5F: rsp=0x{rsp:02x} seq=0x{seq:08x}")
                    if seq < expected_pkts:
                        chunks[seq] = data[8:]
                return b"".join(chunks[i] for i in range(expected_pkts))
            except (TimeoutError, socket.timeout):
                if attempt + 1 >= n_tries:
                    raise
                self.udp_retries += 1
                self._drain_rx()
            finally:
                self.sock.settimeout(old_t)
        raise RuntimeError("unreachable")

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
            assert rsp == RSP_DMA_CAP, f"Unexpected DMA_CAP response: 0x{rsp:02x}"
            chunks[seq] = data[8:]

        raw = b"".join(chunks[i] for i in range(expected_pkts))
        words = np.frombuffer(raw[: n_samples * 4], dtype="<i2").reshape(-1, 2)
        return words[:, 0].astype(np.float64) + 1j * words[:, 1].astype(np.float64)

    def capture_words(self, n_words: int, *, retries: int = 3) -> np.ndarray:
        """Capture `n_words` signed 32-bit telemetry words from AXI-DMA S2MM (8- or 24-word frames)."""
        if self.mock:
            return np.zeros(n_words, dtype=np.int32)

        assert self.sock is not None
        expected_pkts = math.ceil(n_words / SAMPLES_PER_PKT)
        n_tries = max(1, int(retries))
        for attempt in range(n_tries):
            self.sock.sendto(struct.pack("<II", CMD_DMA_CAP, n_words), (self.host, self.port))
            chunks: dict[int, bytes] = {}
            try:
                while len(chunks) < expected_pkts:
                    data = self._recv_expected(RSP_DMA_CAP, bufsize=2048)
                    rsp, seq = struct.unpack("<II", data[:8])
                    assert rsp == RSP_DMA_CAP, f"Unexpected DMA_CAP response: 0x{rsp:02x}"
                    if seq < expected_pkts:
                        chunks[seq] = data[8:]
                raw = b"".join(chunks[i] for i in range(expected_pkts))
                return np.frombuffer(raw[: n_words * 4], dtype="<i4").copy()
            except (TimeoutError, socket.timeout):
                if attempt + 1 >= n_tries:
                    raise
                self.udp_retries += 1
                self._drain_rx()
        raise RuntimeError("unreachable")

    def capture_u32_with_resend(self, n_words: int, max_retries: int = 3) -> np.ndarray:
        """Capture `n_words` uint32 words via `CMD_DMA_CAP` with lossless `CMD_DMA_RESEND` recovery."""
        if self.mock:
            return np.zeros(n_words, dtype=np.uint32)

        sock = self.sock
        assert sock is not None
        expected_pkts = math.ceil(n_words / SAMPLES_PER_PKT)
        chunks: dict[int, bytes] = {}

        def _collect() -> None:
            try:
                while len(chunks) < expected_pkts:
                    data, _ = sock.recvfrom(2048)
                    rsp, seq = struct.unpack("<II", data[:8])
                    if rsp == RSP_DMA_CAP and seq < expected_pkts:
                        chunks[seq] = data[8:]
            except (TimeoutError, socket.timeout):
                pass

        sock.sendto(struct.pack("<II", CMD_DMA_CAP, n_words), (self.host, self.port))
        _collect()
        for _ in range(max(0, int(max_retries))):
            missing = [s for s in range(expected_pkts) if s not in chunks]
            if not missing:
                break
            self.rdm_capture_retries += 1
            runs: list[tuple[int, int]] = []
            for s in missing:
                if runs and s == runs[-1][0] + runs[-1][1]:
                    runs[-1] = (runs[-1][0], runs[-1][1] + 1)
                else:
                    runs.append((s, 1))
            for first, cnt in runs:
                sock.sendto(
                    struct.pack("<IIII", CMD_DMA_RESEND, n_words, first, cnt),
                    (self.host, self.port),
                )
            _collect()

        if len(chunks) < expected_pkts:
            raise TimeoutError(
                f"capture_u32_with_resend: {len(chunks)}/{expected_pkts} UDP chunks after "
                f"{max(0, int(max_retries))} resend rounds"
            )
        raw = b"".join(chunks[i] for i in range(expected_pkts))
        return np.frombuffer(raw[: n_words * 4], dtype="<u4").copy()

    def dma_tx_load(self, words: np.ndarray, *, retries: int = 4) -> int:
        """Upload `uint32`/`int32` MM2S stimulus words into ZUBoard DDR4 `dma_tx_buf`."""
        arr = np.asarray(words, dtype="<u4").ravel()
        if self.mock:
            return int(arr.size)

        assert self.sock is not None
        total = int(arr.size)
        offset = 0
        op_timeout = min(self.timeout, 1.5)
        n_tries = max(1, int(retries))
        while offset < total:
            chunk = arr[offset : offset + SAMPLES_PER_PKT]
            pkt = struct.pack("<III", CMD_DMA_TX_LOAD, offset, int(chunk.size)) + chunk.tobytes()
            next_off = offset
            for attempt in range(n_tries):
                old_t = self.sock.gettimeout()
                try:
                    self.sock.settimeout(op_timeout)
                    self.sock.sendto(pkt, (self.host, self.port))
                    data = self._recv_expected(RSP_DMA_TX_LOAD, bufsize=2048)
                    rsp, next_off = struct.unpack("<II", data[:8])
                    if rsp == RSP_DMA_TX_LOAD:
                        break
                except (TimeoutError, socket.timeout):
                    if attempt + 1 >= n_tries:
                        raise
                    self.udp_retries += 1
                    self._drain_rx()
                finally:
                    self.sock.settimeout(old_t)
            offset = next_off
        return offset

    def dma_stream(self, tx_words: np.ndarray, rx_words: int, *, retries: int = 5) -> np.ndarray:
        """Bidirectional MM2S stimulus + S2MM capture (supports 3-axis Triad mode)."""
        arr = np.asarray(tx_words, dtype="<u4").ravel()
        if self.mock:
            return np.zeros(rx_words, dtype=np.int32)

        n_tx = self.dma_tx_load(arr) if arr.size > 0 else 0
        assert self.sock is not None
        expected_pkts = math.ceil(rx_words / SAMPLES_PER_PKT)
        n_tries = max(1, int(retries))
        for attempt in range(n_tries):
            self.sock.sendto(struct.pack("<III", CMD_DMA_STREAM, n_tx, rx_words), (self.host, self.port))
            chunks: dict[int, bytes] = {}
            try:
                while len(chunks) < expected_pkts:
                    data = self._recv_expected(RSP_DMA_STREAM, bufsize=2048)
                    rsp, seq = struct.unpack("<II", data[:8])
                    assert rsp == RSP_DMA_STREAM, f"Unexpected DMA_STREAM response: 0x{rsp:02x}"
                    if seq < expected_pkts:
                        chunks[seq] = data[8:]
                raw = b"".join(chunks[i] for i in range(expected_pkts))
                return np.frombuffer(raw[: rx_words * 4], dtype="<i4").copy()
            except (TimeoutError, socket.timeout):
                if attempt + 1 >= n_tries:
                    raise
                self.udp_retries += 1
                self._drain_rx()
        raise RuntimeError("unreachable")

    # -------------------------------------------------------------------------
    # Generic A53 <-> R5F Shared-DDR4 Seqlock IPC (CMD_IPC_READ / CMD_IPC_WRITE)
    # -------------------------------------------------------------------------
    def set_mock_ipc_slot(self, slot_id: int, payload: bytes) -> None:
        """Store raw mailbox bytes for an IPC slot in `--mock` mode."""
        self._mock_ipc_slots[int(slot_id)] = bytes(payload)

    def ipc_read(
        self,
        slot_id: int,
        *,
        expected_bytes: int | None = None,
        retries: int = 3,
    ) -> bytes:
        """Read raw bytes from a shared DDR4 IPC slot via `CMD_IPC_READ (0x09)`."""
        slot = int(slot_id)
        if self.mock:
            raw = self._mock_ipc_slots.get(slot, b"")
            if expected_bytes is not None and len(raw) < expected_bytes:
                raise ValueError(
                    f"Mock IPC slot {slot} payload too short: {len(raw)} < {expected_bytes}"
                )
            return raw

        assert self.sock is not None
        last_err: Exception | None = None
        for _ in range(max(1, retries)):
            self.sock.sendto(struct.pack("<II", CMD_IPC_READ, slot), (self.host, self.port))
            data = self._recv_expected(RSP_IPC_READ, bufsize=2048)
            if len(data) < 8:
                last_err = ValueError(f"Short CMD_IPC_READ packet: {len(data)} bytes")
                continue
            rsp, payload_len = struct.unpack("<II", data[:8])
            if rsp != RSP_IPC_READ or payload_len == 0 or len(data) < 8 + payload_len:
                last_err = ValueError(
                    f"Unexpected IPC_READ header for slot {slot}: rsp=0x{rsp:02x}, len={payload_len}"
                )
                continue
            if expected_bytes is not None and payload_len != expected_bytes:
                last_err = ValueError(
                    f"IPC slot {slot} length mismatch: got {payload_len}, expected {expected_bytes}"
                )
                continue
            return data[8 : 8 + payload_len]
        raise ValueError(f"Failed to read IPC slot {slot} after {retries} attempts: {last_err}")

    def ipc_write(self, slot_id: int, payload: bytes) -> int:
        """Write raw bytes to a shared DDR4 IPC slot via `CMD_IPC_WRITE (0x0A)` (seqlock-published on A53)."""
        slot = int(slot_id)
        blob = bytes(payload)
        if self.mock:
            self._mock_ipc_slots[slot] = blob
            return len(blob)

        assert self.sock is not None
        hdr = struct.pack("<III", CMD_IPC_WRITE, slot, len(blob))
        self.sock.sendto(hdr + blob, (self.host, self.port))
        data = self._recv_expected(RSP_IPC_WRITE, bufsize=2048)
        rsp, written = struct.unpack("<II", data[:8])
        assert rsp == RSP_IPC_WRITE, f"Unexpected IPC_WRITE response: 0x{rsp:02x}"
        return written

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None
