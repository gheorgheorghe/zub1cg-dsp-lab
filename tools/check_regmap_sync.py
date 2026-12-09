#!/usr/bin/env python3
"""Verify cross-layer hardware register base addresses & byte offsets across Tcl, RTL, C, and Python.

Mechanically enforces AGENTS.md Invariant #2 so address or offset drift between Vivado BD
(`hw/scripts/create_bd.tcl`), SystemVerilog RTL (`rtl/`), A53/R5F firmware (`sw/`), and
Python host clients (`host/`) fails `make lint-regmap` / `make check`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE_ADDR_CHECKS: list[tuple[str, str, str, int]] = [
    (
        "DSP_SLOT_BASEADDR (Vivado BD)",
        "hw/scripts/create_bd.tcl",
        r"dsp_slot_0/s_axi/reg0\]\s+-offset\s+(0x[0-9A-Fa-f]+)",
        0x80010000,
    ),
    (
        "ZUB1CG_SLOT_DSP_BASE (sw/common/ipc_seqlock.h)",
        "sw/common/ipc_seqlock.h",
        r"#define\s+ZUB1CG_SLOT_DSP_BASE\s+(0x[0-9A-Fa-f]+)U?",
        0x80010000,
    ),
    (
        "S2_DSP_SLOT_BASEADDR (sw/r5f_radar_tracker/src/radar_tracker_core.h)",
        "sw/r5f_radar_tracker/src/radar_tracker_core.h",
        r"#define\s+S2_DSP_SLOT_BASEADDR\s+(0x[0-9A-Fa-f]+)U?",
        0x80010000,
    ),
    (
        "TBD_2P1D_CTRL_BASE (Vivado BD)",
        "hw/scripts/create_bd.tcl",
        r"tbd_2p1d_0/s_axi_CTRL/Reg\]\s+-offset\s+(0x[0-9A-Fa-f]+)",
        0x80020000,
    ),
    (
        "ZUB1CG_SLOT_TBD_CTRL_BASE (sw/common/ipc_seqlock.h)",
        "sw/common/ipc_seqlock.h",
        r"#define\s+ZUB1CG_SLOT_TBD_CTRL_BASE\s+(0x[0-9A-Fa-f]+)U?",
        0x80020000,
    ),
    (
        "TBD_2P1D_CTRL_BASEADDR (sw/r5f_radar_tracker/src/tbd_2p1d_hw.h)",
        "sw/r5f_radar_tracker/src/tbd_2p1d_hw.h",
        r"#define\s+TBD_2P1D_CTRL_BASEADDR\s+(0x[0-9A-Fa-f]+)U?",
        0x80020000,
    ),
    (
        "TBD CTRL base (sw/tbd_silicon_test.tcl)",
        "sw/tbd_silicon_test.tcl",
        r"set\s+CTRL\s+(0x[0-9A-Fa-f]+)",
        0x80020000,
    ),
]

# Stage 2 Radar register byte offsets: (name, rtl_signal, c_macro, py_const)
STAGE2_OFFSET_MAP: list[tuple[str, str, str, str]] = [
    ("CTRL", "reg_ctrl", "S2_REG_CTRL", "REG_RADAR_CTRL"),
    ("CFAR_CFG", "reg_cfar_cfg", "S2_REG_CFAR_CFG", "REG_RADAR_CFAR_CFG"),
    ("CFAR_MIN_POW", "reg_cfar_min_pow", "S2_REG_CFAR_MIN_POW", "REG_RADAR_CFAR_MIN_POW"),
    ("ECHO_NOISE_CFG", "reg_echo_noise", "S2_REG_ECHO_NOISE_CFG", "REG_RADAR_ECHO_NOISE_CFG"),
    ("ECHO_CLUT_TGT", "reg_echo_clut", "S2_REG_ECHO_CLUT_TGT", "REG_RADAR_ECHO_CLUT_TGT"),
    ("STATUS", "status_word", "S2_REG_STATUS", "REG_RADAR_STATUS"),
    ("CPI_COUNT", "rdm_cpi_count", "S2_REG_CPI_COUNT", "REG_RADAR_CPI_COUNT"),
    ("ECHO_CPI_COUNT", "echo_cpi_count", "S2_REG_ECHO_CPI_COUNT", "REG_RADAR_ECHO_CPI_COUNT"),
    ("GRID_INFO", "grid_info_word", "S2_REG_GRID_INFO", "REG_RADAR_GRID_INFO"),
    ("DET_FIFO_META", "det_head_meta", "S2_REG_DET_FIFO_META", "REG_RADAR_DET_FIFO_META"),
    ("DET_FIFO_POW", "det_head_pow", "S2_REG_DET_FIFO_POW", "REG_RADAR_DET_FIFO_POW"),
    ("DET_FIFO_NOISE", "det_head_noise", "S2_REG_DET_FIFO_NOISE", "REG_RADAR_DET_FIFO_NOISE"),
    ("SCRATCH", "reg_scratch", "S2_REG_SCRATCH", "REG_RADAR_SCRATCH"),
    ("VERSION", "VERSION_ID", "S2_REG_VERSION", "REG_RADAR_VERSION"),
]


def parse_sv_word_offsets(path: Path) -> dict[str, int]:
    """Parse `6'd<N>: bus_rd_data = <expr>;` entries into byte offsets (N * 4)."""
    text = path.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    for m in re.finditer(r"6'd(\d+)\s*:\s*bus_rd_data\s*=\s*([A-Za-z0-9_]+)\s*;", text):
        out[m.group(2)] = int(m.group(1)) * 4
    return out


def parse_c_defines(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    for m in re.finditer(r"#define\s+([A-Z0-9_]+)\s+0x([0-9A-Fa-f]+)U?", text):
        out[m.group(1)] = int(m.group(2), 16)
    return out


def parse_py_hex_consts(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    for m in re.finditer(r"^([A-Z0-9_]+)\s*=\s*0x([0-9A-Fa-f]+)", text, re.MULTILINE):
        out[m.group(1)] = int(m.group(2), 16)
    return out


def main() -> int:
    errors: list[str] = []
    verified = 0

    # 1. Cross-layer base addresses
    for label, rel_path, pattern, expected in BASE_ADDR_CHECKS:
        path = REPO_ROOT / rel_path
        if not path.is_file():
            errors.append(f"MISSING {rel_path} ({label})")
            continue
        m = re.search(pattern, path.read_text(encoding="utf-8"))
        if not m:
            errors.append(f"PATTERN NOT FOUND in {rel_path} for {label}")
            continue
        actual = int(m.group(1), 16)
        if actual != expected:
            errors.append(f"MISMATCH {label}: expected 0x{expected:08X}, got 0x{actual:08X} in {rel_path}")
        else:
            verified += 1

    # 2. Stage 2 Radar byte offsets across RTL <-> C <-> Python
    s2_sv = parse_sv_word_offsets(REPO_ROOT / "rtl/radar_rf/radar_rf_axis_wrap.sv")
    s2_c = parse_c_defines(REPO_ROOT / "sw/r5f_radar_tracker/src/radar_tracker_core.h")
    s2_py = parse_py_hex_consts(REPO_ROOT / "host/radar_client.py")

    for name, sv_sig, c_mac, py_const in STAGE2_OFFSET_MAP:
        v_sv = s2_sv.get(sv_sig)
        v_c = s2_c.get(c_mac)
        v_py = s2_py.get(py_const)
        if v_sv is None or v_c is None or v_py is None:
            errors.append(
                f"MISSING Stage 2 offset {name}: rtl({sv_sig})={v_sv}, c({c_mac})={v_c}, py({py_const})={v_py}"
            )
        elif not (v_sv == v_c == v_py):
            errors.append(
                f"DRIFT Stage 2 offset {name}: rtl=0x{v_sv:02X}, c=0x{v_c:02X}, py=0x{v_py:02X}"
            )
        else:
            verified += 1

    # 3. Stage 1 MEMS VERSION (0xEC) & FRAME_CNT (0xE8) match A53 net bridge
    s1_sv = parse_sv_word_offsets(REPO_ROOT / "rtl/mems_hil/mems_hil_axis_wrap.sv")
    if s1_sv.get("VERSION_ID") != 0xEC:
        errors.append(f"DRIFT Stage 1 MEMS VERSION_ID offset: got {s1_sv.get('VERSION_ID')}")
    else:
        verified += 1
    if s1_sv.get("frame_cnt") != 0xE8:
        errors.append(f"DRIFT Stage 1 MEMS frame_cnt offset: got {s1_sv.get('frame_cnt')}")
    else:
        verified += 1

    if errors:
        for e in errors:
            print(f"[regmap-sync] {e}", file=sys.stderr)
        return 1
    print(f"OK: {verified} cross-layer register base addresses and byte offsets verified in sync.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
