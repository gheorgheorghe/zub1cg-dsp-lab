#!/usr/bin/env python3
"""ZUBoard 1CG Bench MCP Server.

Wraps host/zuboard_client.py to expose safe, structured AXI-Lite register
inspection/control and AXI-DMA capture diagnostics over GbE UDP
(default 192.168.1.10:5000) or offline --mock mode.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ModuleNotFoundError:
    from mcp.server.fastmcp import FastMCP

# Ensure zub1cg-dsp-lab root is importable regardless of CWD
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from host.zuboard_client import (  # noqa: E402
    PL_CLK_HZ,
    REG_CTRL,
    REG_FREQ_WORD,
    REG_PHASE_OFF,
    REG_PKT_LEN,
    REG_SAMPLE_CNT,
    REG_STATUS,
    REG_VERSION,
    ZUBoardClient,
)

MAX_CAPTURE_SAMPLES = 16384
MIN_CAPTURE_SAMPLES = 64

# Stage 1 MEMS HIL read-only register offsets (rtl/mems_hil/mems_hil_axis_wrap.sv)
S1_REG_DX_RO      = 0xC0
S1_REG_DY_RO      = 0xC4
S1_REG_SX_RO      = 0xC8
S1_REG_SY_RO      = 0xCC
S1_REG_PLL_ADJ_RO = 0xD0
S1_REG_AGC_ADJ_RO = 0xD4
S1_REG_CLQ_ADJ_RO = 0xD8
S1_REG_FTR_ADJ_RO = 0xDC
S1_REG_PICKOFF_XY = 0xE0
S1_REG_STATUS     = 0xE4
S1_REG_FRAME_CNT  = 0xE8
S1_REG_VERSION    = 0xEC

mcp = FastMCP("zub1cg-bench")


def _to_s32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if val >= 0x80000000 else val


def _validate_offset(offset: int, *, writable: bool = False) -> None:
    if not isinstance(offset, int) or offset < 0 or offset > 0xFC or (offset % 4) != 0:
        raise ValueError(f"Offset must be a 4-byte aligned integer in 0x00..0xFC, got {offset!r}")
    if writable and offset >= 0xC0:
        raise ValueError(f"Refusing write to read-only register offset 0x{offset:02X} (>= 0xC0)")


def _make_client(host: str, port: int, timeout: float, mock: bool) -> ZUBoardClient:
    return ZUBoardClient(host=host, port=port, timeout=timeout, mock=mock)


def _close_client(client: ZUBoardClient) -> None:
    if client.sock is not None:
        client.sock.close()


@mcp.tool()
def zuboard_read_reg(
    offset: int,
    host: str = "192.168.1.10",
    port: int = 5000,
    timeout_s: float = 2.0,
    mock: bool = False,
) -> dict[str, Any]:
    """Read a 32-bit AXI-Lite register from the ZUBoard 1CG DSP slot (offset 0x00..0xFC, 4-byte aligned)."""
    _validate_offset(offset, writable=False)
    client = _make_client(host, port, timeout_s, mock)
    try:
        val = client.reg_read(offset)
        return {
            "host": "mock" if mock else f"{host}:{port}",
            "offset_hex": f"0x{offset:02X}",
            "value_hex": f"0x{val:08X}",
            "value_u32": val,
            "value_s32": _to_s32(val),
        }
    finally:
        _close_client(client)


@mcp.tool()
def zuboard_write_reg(
    offset: int,
    value: int,
    host: str = "192.168.1.10",
    port: int = 5000,
    timeout_s: float = 2.0,
    mock: bool = False,
) -> dict[str, Any]:
    """Write a 32-bit AXI-Lite RW register (0x00..0xBC, 4-byte aligned) on the ZUBoard 1CG DSP slot."""
    _validate_offset(offset, writable=True)
    client = _make_client(host, port, timeout_s, mock)
    try:
        rb = client.reg_write(offset, value & 0xFFFFFFFF)
        return {
            "host": "mock" if mock else f"{host}:{port}",
            "offset_hex": f"0x{offset:02X}",
            "written_hex": f"0x{value & 0xFFFFFFFF:08X}",
            "readback_hex": f"0x{rb:08X}",
            "readback_u32": rb,
        }
    finally:
        _close_client(client)


@mcp.tool()
def zuboard_get_status(
    host: str = "192.168.1.10",
    port: int = 5000,
    timeout_s: float = 2.0,
    mock: bool = False,
) -> dict[str, Any]:
    """Read ZUBoard 1CG DSP slot version, control/status flags, and live telemetry snapshot (Stage 0 or Stage 1)."""
    client = _make_client(host, port, timeout_s, mock)
    try:
        s1_ver = client.reg_read(S1_REG_VERSION)
        if (s1_ver >> 16) == 0x5A55:
            ctrl = client.reg_read(REG_CTRL)
            status = client.reg_read(S1_REG_STATUS)
            frame_cnt = client.reg_read(S1_REG_FRAME_CNT)
            dx = _to_s32(client.reg_read(S1_REG_DX_RO)) / float(1 << 22)
            dy = _to_s32(client.reg_read(S1_REG_DY_RO)) / float(1 << 22)
            sx = _to_s32(client.reg_read(S1_REG_SX_RO)) / float(1 << 22)
            sy = _to_s32(client.reg_read(S1_REG_SY_RO)) / float(1 << 22)
            pll_adj = _to_s32(client.reg_read(S1_REG_PLL_ADJ_RO))
            agc_adj = _to_s32(client.reg_read(S1_REG_AGC_ADJ_RO)) / float(1 << 22)
            clq_adj = _to_s32(client.reg_read(S1_REG_CLQ_ADJ_RO)) / float(1 << 22)
            ftr_adj = _to_s32(client.reg_read(S1_REG_FTR_ADJ_RO)) / float(1 << 22)
            return {
                "host": "mock" if mock else f"{host}:{port}",
                "stage": "stage1_mems_hil",
                "version_hex": f"0x{s1_ver:08X}",
                "ctrl_hex": f"0x{ctrl:08X}",
                "ctrl_flags": {
                    "run": bool(ctrl & (1 << 0)),
                    "pll_en": bool(ctrl & (1 << 1)),
                    "agc_en": bool(ctrl & (1 << 2)),
                    "clq_en": bool(ctrl & (1 << 3)),
                    "ftr_en": bool(ctrl & (1 << 4)),
                    "core_rst": bool(ctrl & (1 << 5)),
                    "stream_rate_en": bool(ctrl & (1 << 8)),
                    "mode_swap": bool(ctrl & (1 << 9)),
                    "raw_host": bool(ctrl & (1 << 10)),
                    "clq_slew_freeze": bool(ctrl & (1 << 11)),
                },
                "status_hex": f"0x{status:08X}",
                "status_flags": {
                    "ready": bool(status & (1 << 0)),
                    "step_done_sticky": bool(status & (1 << 1)),
                    "running": bool(status & (1 << 2)),
                    "stream_overflow": bool(status & (1 << 3)),
                    "clq_slew_hold": bool(status & (1 << 4)),
                },
                "frame_count": frame_cnt,
                "demod_q2_22": {"dx": dx, "dy": dy, "sx": sx, "sy": sy},
                "loop_outputs": {
                    "pll_adj_lsb": pll_adj,
                    "agc_adj_q10_22": agc_adj,
                    "clq_adj_q10_22": clq_adj,
                    "ftr_adj_q10_22": ftr_adj,
                },
            }

        # Fallback: Stage 0 shell registers
        ver = client.reg_read(REG_VERSION)
        ctrl = client.reg_read(REG_CTRL)
        ftw = client.reg_read(REG_FREQ_WORD)
        pkt_len = client.reg_read(REG_PKT_LEN)
        phase_off = client.reg_read(REG_PHASE_OFF)
        status = client.reg_read(REG_STATUS)
        sample_cnt = client.reg_read(REG_SAMPLE_CNT)
        return {
            "host": "mock" if mock else f"{host}:{port}",
            "stage": "stage0_shell",
            "version_hex": f"0x{ver:08X}",
            "ctrl_hex": f"0x{ctrl:08X}",
            "status_hex": f"0x{status:08X}",
            "nco_freq_hz": (ftw / float(1 << 32)) * PL_CLK_HZ,
            "freq_word": ftw,
            "pkt_len": pkt_len,
            "phase_offset": phase_off,
            "sample_count": sample_cnt,
        }
    finally:
        _close_client(client)


@mcp.tool()
def zuboard_set_nco_freq(
    freq_hz: float,
    clk_hz: float = PL_CLK_HZ,
    host: str = "192.168.1.10",
    port: int = 5000,
    timeout_s: float = 2.0,
    mock: bool = False,
) -> dict[str, Any]:
    """Program the Stage 0 NCO frequency tuning word (REG_FREQ_WORD at 0x04)."""
    if freq_hz < 0 or freq_hz >= clk_hz / 2.0:
        raise ValueError(f"freq_hz must be in [0, {clk_hz / 2.0}), got {freq_hz}")
    client = _make_client(host, port, timeout_s, mock)
    try:
        ftw = client.set_nco_freq(freq_hz, clk_hz=clk_hz)
        actual_hz = (ftw / float(1 << 32)) * clk_hz
        return {
            "host": "mock" if mock else f"{host}:{port}",
            "requested_hz": freq_hz,
            "actual_hz": actual_hz,
            "freq_word_hex": f"0x{ftw:08X}",
            "freq_word_u32": ftw,
        }
    finally:
        _close_client(client)


@mcp.tool()
def zuboard_dma_capture_summary(
    n_samples: int = 2048,
    sample_rate_hz: float = PL_CLK_HZ,
    host: str = "192.168.1.10",
    port: int = 5000,
    timeout_s: float = 2.0,
    mock: bool = False,
) -> dict[str, Any]:
    """Capture packed Q1.15 I/Q samples via AXI-DMA S2MM (64..16384 samples) and return FFT/SFDR diagnostics."""
    if n_samples < MIN_CAPTURE_SAMPLES or n_samples > MAX_CAPTURE_SAMPLES:
        raise ValueError(f"n_samples must be in [{MIN_CAPTURE_SAMPLES}, {MAX_CAPTURE_SAMPLES}], got {n_samples}")
    client = _make_client(host, port, timeout_s, mock)
    try:
        iq = client.capture_iq(n_samples)
        n = len(iq)
        win = np.hanning(n)
        spec = np.fft.fft(iq * win)
        mag = np.abs(spec) + 1e-12
        mag_db = 20.0 * np.log10(mag)
        peak_bin = int(np.argmax(mag_db))
        peak_db = float(mag_db[peak_bin])
        freqs = np.fft.fftfreq(n, d=1.0 / sample_rate_hz)

        # Mask +/- 5 bins around peak (and DC bin 0) to estimate SFDR
        mask = np.ones(n, dtype=bool)
        for k in range(-5, 6):
            mask[(peak_bin + k) % n] = False
        mask[0] = False
        spur_db = float(np.max(mag_db[mask])) if np.any(mask) else peak_db
        sfdr_dbc = peak_db - spur_db

        rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
        peak_amp = float(np.max(np.abs(iq)))
        preview = [[float(z.real), float(z.imag)] for z in iq[:8]]
        return {
            "host": "mock" if mock else f"{host}:{port}",
            "n_samples": n,
            "rms_counts": rms,
            "peak_counts": peak_amp,
            "dominant_bin": peak_bin,
            "dominant_freq_hz": float(freqs[peak_bin]),
            "estimated_sfdr_dbc": sfdr_dbc if math.isfinite(sfdr_dbc) else None,
            "first_8_iq": preview,
        }
    finally:
        _close_client(client)


if __name__ == "__main__":
    mcp.run(transport="stdio")
