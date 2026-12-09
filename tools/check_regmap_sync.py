#!/usr/bin/env python3
"""Verify cross-layer hardware register base addresses stay in sync across Tcl, C, and Python.

Mechanically enforces AGENTS.md Invariant #2 so address drift between Vivado BD
(`hw/scripts/create_bd.tcl`), A53/R5F firmware (`sw/`), and XSDB/host scripts fails `make lint`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CHECKS: list[tuple[str, str, str, int]] = [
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


def main() -> int:
    errors: list[str] = []
    for label, rel_path, pattern, expected in CHECKS:
        path = REPO_ROOT / rel_path
        if not path.is_file():
            errors.append(f"MISSING {rel_path} ({label})")
            continue
        text = path.read_text(encoding="utf-8")
        m = re.search(pattern, text)
        if not m:
            errors.append(f"PATTERN NOT FOUND in {rel_path} for {label}")
            continue
        actual = int(m.group(1), 16)
        if actual != expected:
            errors.append(f"MISMATCH {label}: expected 0x{expected:08X}, got 0x{actual:08X} in {rel_path}")

    if errors:
        for e in errors:
            print(f"[regmap-sync] {e}", file=sys.stderr)
        return 1
    print(f"OK: {len(CHECKS)} cross-layer register base addresses verified in sync.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
