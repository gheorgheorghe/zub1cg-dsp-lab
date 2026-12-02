#!/usr/bin/env python3
"""ZUBoard 1CG FPGA & Simulation Status Checker (`make status`).

Inspects all four layers of the FPGA workflow:
  1. USB / JTAG / UART hardware presence & open serial ports (/sys + /proc/*/fd)
  2. Live ZUBoard 1CG GbE UDP probe (192.168.1.10:5000, Stage 0 & Stage 1 v4)
  3. Vivado / Vitis hardware & firmware builds (/proc)
  4. Host RTL simulations & golden-model tests (Verilator / cocotb / pytest)

Zero external dependencies (Python stdlib only). Safe to run alongside active
HIL runs: skips UDP probing when a JTAG or host HIL process is already active
unless --force-probe is passed.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import socket
import struct
import sys
import time
from typing import Any

# Default ZUBoard 1CG lwIP UDP bridge endpoint
DEFAULT_HOST = "192.168.1.10"
DEFAULT_PORT = 5000
DEFAULT_TIMEOUT = 0.25

CMD_REG_READ = 0x01
RSP_REG_READ = 0x81

# Known USB VID:PID pairs for ZUBoard 1CG / Xilinx JTAG / FTDI UART bridges
KNOWN_FPGA_USB_VIDS = {
    "0403": "FTDI",    # FT2232H / FT4232H / FT232 (Avnet ZUBoard JTAG+UART)
    "03fd": "Xilinx",  # Platform Cable USB / Digilent-Xilinx
    "1443": "Digilent",
}

# Stage 1 (mems_hil_axis_wrap) & Stage 0 (axil_regfile) register offsets
S1_REG_CTRL = 0x00
S1_REG_STATUS = 0xE4
S1_REG_FRAME_CNT = 0xE8
S1_REG_VERSION = 0xEC

S0_REG_CTRL = 0x00
S0_REG_STATUS = 0x30
S0_REG_SAMPLE_CNT = 0x34
S0_REG_VERSION = 0x38

KNOWN_VERSIONS = {
    0x5A550001: "Stage 0 DSP Shell",
    0x5A550101: "Stage 1 v1 MEMS HIL",
    0x5A550102: "Stage 1 v2 MEMS HIL",
    0x5A550103: "Stage 1 v3 MEMS HIL",
    0x5A550104: "Stage 1 v4 MEMS HIL (SelfCal)",
}

# Host HIL scripts that talk to the live ZUBoard unless --mock is passed
HIL_SCRIPT_RE = re.compile(
    r"(?:^|/)(?:zuboard_client|gyro_dashboard|benchmark_fpga_vs_float|"
    r"run_temp_ramp_hw|run_v3_fpga_demos|run_v4_selfcal_fpga_demo|"
    r"run_.*fpga.*|hil_.*)\.py\b"
)

JTAG_BIN_RE = re.compile(
    r"(?:^|/)(?:hw_server|cs_server|xsdb|xsct|openocd)\b|"
    r"(?:boot_jtag|diag_jtag|mdio_ksz9131)\.tcl\b"
)

BUILD_RE = re.compile(
    r"(?:^|/)(?:vivado|vitis|vitis-run|rdi_vivado|loader)\b.*(?:-mode|create_bd|build_bit|build_vitis|vivado|vitis)|"
    r"(?:^|/)(?:vivado|vitis|vitis-run)\s|"
    r"\b(?:create_bd|build_bit)\.tcl\b|"
    r"\bbuild_vitis\.py\b|"
    r"\bmake\b.*zub1cg-dsp-lab.*\b(?:bd|bit|sw|boot)\b"
)

SIM_RE = re.compile(
    r"zub1cg-dsp-lab/sim/sim_build/|"
    r"(?:^|/)verilator(?:_bin)?\b|"
    r"\bpytest\b.*\b(?:sim/test_|model/test_mems_model)|"
    r"\bmake\b.*zub1cg-dsp-lab.*\b(?:sim(?:-[a-z0-9-]+)?|lint|test-model|plot-(?:space-)?[dh]rg)\b"
)

# Idle Xilinx tray updater daemon (ignore)
IGNORE_RE = re.compile(
    r"/Xilinx/xic/|com\.xilinx\.xic\.XIC|fpga_status\.py|agy_statusline\.py"
)


def _ansi(code: str, enabled: bool) -> str:
    return code if enabled else ""


def _fmt_elapsed(seconds: float) -> str:
    sec = max(0, int(seconds))
    days, rem = divmod(sec, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d{hours:02d}h"
    if hours > 0:
        return f"{hours}h{mins:02d}m"
    if mins > 0:
        return f"{mins}m{secs:02d}s"
    return f"{secs}s"


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def _system_uptime_s() -> float:
    txt = _read_text("/proc/uptime")
    if txt:
        try:
            return float(txt.split()[0])
        except (ValueError, IndexError):
            pass
    return 0.0


def _proc_info(pid: int, uptime_s: float, clk_tck: int, page_size: int) -> dict[str, Any] | None:
    base = f"/proc/{pid}"
    try:
        with open(f"{base}/cmdline", "rb") as fh:
            raw_cmd = fh.read()
    except OSError:
        return None
    if not raw_cmd:
        return None

    argv = [a.decode("utf-8", errors="replace") for a in raw_cmd.split(b"\x00") if a]
    if not argv:
        return None
    cmd = " ".join(argv)

    stat_raw = _read_text(f"{base}/stat")
    state = "?"
    elapsed_s = 0.0
    ppid = 0
    if stat_raw:
        rparen = stat_raw.rfind(")")
        if rparen != -1:
            fields = stat_raw[rparen + 2 :].split()
            if len(fields) >= 20:
                state = fields[0]
                try:
                    ppid = int(fields[1])
                    start_ticks = int(fields[19])
                    elapsed_s = max(0.0, uptime_s - (start_ticks / float(clk_tck)))
                except ValueError:
                    pass

    rss_mib = 0.0
    statm = _read_text(f"{base}/statm")
    if statm:
        parts = statm.split()
        if len(parts) >= 2:
            try:
                rss_mib = (int(parts[1]) * page_size) / (1024.0 * 1024.0)
            except ValueError:
                pass

    return {
        "pid": pid,
        "ppid": ppid,
        "state": state,
        "elapsed_s": round(elapsed_s, 1),
        "rss_mib": round(rss_mib, 1),
        "argv": argv,
        "cmd": cmd,
    }


def _classify_process(cmd: str, argv: list[str], cwd: str) -> tuple[str, str] | None:
    if IGNORE_RE.search(cmd):
        return None

    exe0 = os.path.basename(argv[0]) if argv else ""

    # 1. JTAG / debug bridge processes
    if exe0 in ("hw_server", "cs_server", "xsdb", "xsct", "openocd") or JTAG_BIN_RE.search(cmd):
        label = exe0 or "jtag"
        for tok in argv[1:]:
            if tok.endswith(".tcl"):
                label = f"{exe0} {os.path.basename(tok)}"
                break
        return "hw_jtag", label

    # 2. Live host HIL scripts talking to ZUBoard (skip --mock)
    if HIL_SCRIPT_RE.search(cmd) and "--mock" not in argv:
        script = ""
        for tok in argv:
            if tok.endswith(".py"):
                script = os.path.basename(tok)
                break
        return "hw_hil", script or "host HIL client"

    # 3. Vivado / Vitis hardware & firmware builds
    if exe0 in ("vivado", "vitis", "vitis-run", "rdi_vivado") or BUILD_RE.search(cmd):
        # Ignore bare `make status` / `make watch-status`
        if exe0 == "make" and any(t in ("status", "watch-status") for t in argv[1:]):
            return None
        label = exe0
        for tok in argv[1:]:
            if tok.endswith((".tcl", ".py")):
                label = f"{exe0} {os.path.basename(tok)}"
                break
        return "build", label

    # 4. Verilator / cocotb / golden-model simulations
    in_lab = "zub1cg-dsp-lab" in cmd or "zub1cg-dsp-lab" in cwd
    if SIM_RE.search(cmd) or (
        in_lab
        and (
            "pytest" in cmd
            or "cocotb" in cmd
            or "sim_build" in cmd
            or (exe0 == "make" and any(t.startswith(("sim", "lint", "test-model", "plot-")) for t in argv[1:]))
        )
    ):
        if exe0 == "make" and any(t in ("status", "watch-status") for t in argv[1:]):
            return None
        label = exe0
        for tok in argv:
            if "sim_build/" in tok:
                label = f"verilator:{os.path.basename(tok)}"
                break
            if tok.endswith(".py") and ("test_" in tok or "model/" in tok):
                label = f"pytest {os.path.basename(tok)}"
                break
        if exe0 == "make":
            targets = [t for t in argv[1:] if not t.startswith("-") and "=" not in t and "/" not in t]
            if targets:
                label = f"make {' '.join(targets)}"
        return "sim", label

    return None


def scan_processes() -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Scan /proc for FPGA processes and open /dev/ttyUSB* / /dev/ttyACM* handles."""
    my_pid = os.getpid()
    my_ppid = os.getppid()
    uptime_s = _system_uptime_s()
    clk_tck = os.sysconf("SC_CLK_TCK")
    page_size = os.sysconf("SC_PAGE_SIZE")

    categorized: dict[str, list[dict[str, Any]]] = {
        "hw_jtag": [],
        "hw_hil": [],
        "build": [],
        "sim": [],
    }
    open_serial: list[dict[str, Any]] = []

    try:
        entries = os.listdir("/proc")
    except OSError:
        return categorized, open_serial

    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue

        info = _proc_info(pid, uptime_s, clk_tck, page_size)
        if info is None:
            continue

        # Skip immediate parent wrapper like `make status`
        if pid == my_ppid and info["argv"]:
            p0 = os.path.basename(info["argv"][0])
            if p0 in ("make", "watch") or "fpga_status" in info["cmd"]:
                continue

        # Check open serial ports (/dev/ttyUSB* or /dev/ttyACM*)
        fd_dir = f"/proc/{pid}/fd"
        try:
            for fd_name in os.listdir(fd_dir):
                try:
                    target = os.readlink(f"{fd_dir}/{fd_name}")
                except OSError:
                    continue
                if target.startswith(("/dev/ttyUSB", "/dev/ttyACM")):
                    open_serial.append(
                        {
                            "device": target,
                            "pid": pid,
                            "elapsed_s": info["elapsed_s"],
                            "cmd": info["cmd"],
                        }
                    )
                    break
        except OSError:
            pass

        try:
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            cwd = ""

        cls = _classify_process(info["cmd"], info["argv"], cwd)
        if cls is not None:
            cat, label = cls
            info["label"] = label
            categorized[cat].append(info)

    for cat in categorized:
        categorized[cat].sort(key=lambda x: x["elapsed_s"], reverse=True)
    return categorized, open_serial


def scan_usb_and_serial() -> dict[str, Any]:
    """Detect attached FTDI/Xilinx USB JTAG/UART bridges and /dev/ttyUSB* devices."""
    usb_devices: list[dict[str, str]] = []
    for dev_dir in sorted(glob.glob("/sys/bus/usb/devices/*")):
        vid = _read_text(os.path.join(dev_dir, "idVendor")).lower()
        if vid not in KNOWN_FPGA_USB_VIDS:
            continue
        pid = _read_text(os.path.join(dev_dir, "idProduct")).lower()
        mfg = _read_text(os.path.join(dev_dir, "manufacturer")) or KNOWN_FPGA_USB_VIDS[vid]
        prod = _read_text(os.path.join(dev_dir, "product")) or "USB-JTAG/UART"
        serial = _read_text(os.path.join(dev_dir, "serial"))
        usb_devices.append(
            {
                "vid_pid": f"{vid}:{pid}",
                "manufacturer": mfg,
                "product": prod,
                "serial": serial,
                "sysfs": os.path.basename(dev_dir),
            }
        )

    tty_devices = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return {
        "usb_bridges": usb_devices,
        "tty_devices": tty_devices,
    }


def _udp_reg_read(sock: socket.socket, host: str, port: int, offset: int) -> int:
    sock.sendto(struct.pack("<II", CMD_REG_READ, offset), (host, port))
    data, _ = sock.recvfrom(64)
    if len(data) < 8:
        raise RuntimeError(f"Short UDP reply ({len(data)} B)")
    rsp, val = struct.unpack("<II", data[:8])
    if rsp != RSP_REG_READ:
        raise RuntimeError(f"Unexpected UDP response opcode 0x{rsp:02x}")
    return val


def probe_board_udp(host: str, port: int, timeout: float) -> dict[str, Any]:
    """Non-intrusive read-only UDP probe of ZUBoard 1CG lwIP bridge."""
    res: dict[str, Any] = {
        "probed": True,
        "reachable": False,
        "host": host,
        "port": port,
    }
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(timeout)
    try:
        # Try Stage 1 VERSION register (0xEC) first
        ver_s1 = _udp_reg_read(sock, host, port, S1_REG_VERSION)
        res["reachable"] = True

        if (ver_s1 >> 16) == 0x5A55:
            stage = "stage1"
            version = ver_s1
            ctrl = _udp_reg_read(sock, host, port, S1_REG_CTRL)
            status = _udp_reg_read(sock, host, port, S1_REG_STATUS)
            c0 = _udp_reg_read(sock, host, port, S1_REG_FRAME_CNT)
            t0 = time.monotonic()
            time.sleep(0.06)
            c1 = _udp_reg_read(sock, host, port, S1_REG_FRAME_CNT)
            dt = max(1e-3, time.monotonic() - t0)
            delta = (c1 - c0) & 0xFFFFFFFF
            res.update(
                {
                    "stage": stage,
                    "version_hex": f"0x{version:08X}",
                    "version_name": KNOWN_VERSIONS.get(version, f"ZUBoard 0x{version:08X}"),
                    "ctrl_hex": f"0x{ctrl:08X}",
                    "status_hex": f"0x{status:08X}",
                    "pl_run_en": bool(ctrl & 0x1),
                    "pl_soft_rst": bool(ctrl & 0x20),
                    "stream_ovf": bool(status & 0x8),
                    "clq_slew_hold": bool(status & 0x10),
                    "counter_name": "frame_cnt",
                    "counter": c1,
                    "counter_rate_hz": round(delta / dt, 1),
                    "pl_ticking": delta > 0,
                }
            )
            return res

        # Fall back to Stage 0 VERSION register (0x38)
        ver_s0 = _udp_reg_read(sock, host, port, S0_REG_VERSION)
        ctrl = _udp_reg_read(sock, host, port, S0_REG_CTRL)
        status = _udp_reg_read(sock, host, port, S0_REG_STATUS)
        c0 = _udp_reg_read(sock, host, port, S0_REG_SAMPLE_CNT)
        t0 = time.monotonic()
        time.sleep(0.06)
        c1 = _udp_reg_read(sock, host, port, S0_REG_SAMPLE_CNT)
        dt = max(1e-3, time.monotonic() - t0)
        delta = (c1 - c0) & 0xFFFFFFFF
        res.update(
            {
                "stage": "stage0" if (ver_s0 >> 16) == 0x5A55 else "unknown",
                "version_hex": f"0x{ver_s0:08X}",
                "version_name": KNOWN_VERSIONS.get(ver_s0, f"Unknown PL (0x{ver_s0:08X})"),
                "ctrl_hex": f"0x{ctrl:08X}",
                "status_hex": f"0x{status:08X}",
                "pl_run_en": bool(ctrl & 0x1),
                "counter_name": "sample_cnt",
                "counter": c1,
                "counter_rate_hz": round(delta / dt, 1),
                "pl_ticking": delta > 0,
            }
        )
        return res
    except (socket.timeout, TimeoutError):
        res["error"] = "timeout (board powered off or Ethernet link down)"
        return res
    except OSError as exc:
        res["error"] = f"{exc.strerror or exc}"
        return res
    except Exception as exc:
        res["error"] = str(exc)
        return res
    finally:
        sock.close()


def collect_status(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    timeout: float = DEFAULT_TIMEOUT,
    do_probe: bool = True,
    force_probe: bool = False,
) -> dict[str, Any]:
    procs, open_serial = scan_processes()
    hw = scan_usb_and_serial()

    board_busy_reasons: list[str] = []
    if procs["hw_jtag"]:
        board_busy_reasons.append(f"JTAG ({len(procs['hw_jtag'])} proc)")
    if procs["hw_hil"]:
        board_busy_reasons.append(f"Host HIL ({len(procs['hw_hil'])} proc)")
    if open_serial:
        devs = sorted({s["device"] for s in open_serial})
        board_busy_reasons.append(f"UART open ({', '.join(devs)})")

    board_busy = bool(board_busy_reasons)

    if not do_probe:
        udp: dict[str, Any] = {"probed": False, "skipped_reason": "--no-probe"}
    elif board_busy and not force_probe:
        udp = {
            "probed": False,
            "skipped_reason": "board busy (pass --force-probe to query anyway)",
        }
    else:
        udp = probe_board_udp(host, port, timeout)

    host_busy_reasons: list[str] = []
    if procs["build"]:
        host_busy_reasons.append(f"Vivado/Vitis build ({len(procs['build'])})")
    if procs["sim"]:
        host_busy_reasons.append(f"RTL sim/test ({len(procs['sim'])})")
    host_busy = bool(host_busy_reasons)

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "board_safe_to_power_off": not board_busy,
        "board_busy": board_busy,
        "board_busy_reasons": board_busy_reasons,
        "host_busy": host_busy,
        "host_busy_reasons": host_busy_reasons,
        "hardware": hw,
        "open_serial": open_serial,
        "udp": udp,
        "processes": procs,
    }


def render_report(status: dict[str, Any], use_color: bool = True) -> str:
    R = _ansi("\033[0m", use_color)
    B = _ansi("\033[1m", use_color)
    D = _ansi("\033[2m", use_color)
    G = _ansi("\033[32m", use_color)
    Y = _ansi("\033[33m", use_color)
    RD = _ansi("\033[31m", use_color)
    C = _ansi("\033[36m", use_color)
    M = _ansi("\033[35m", use_color)

    lines: list[str] = []
    lines.append(f"{B}ZUBoard 1CG / FPGA Status{R}  {D}({status['timestamp']}){R}")
    lines.append(f"{D}{'─' * 64}{R}")

    # 1. Verdicts
    if status["board_safe_to_power_off"]:
        lines.append(f"  {B}BOARD :{R} {B}{G}SAFE TO POWER OFF{R}  {D}(no JTAG, UART, or host HIL active){R}")
    else:
        reasons = ", ".join(status["board_busy_reasons"])
        lines.append(f"  {B}BOARD :{R} {B}{RD}BUSY — DO NOT POWER OFF{R}  {Y}({reasons}){R}")

    if not status["host_busy"]:
        lines.append(f"  {B}HOST  :{R} {G}IDLE{R}  {D}(no Vivado/Vitis builds or RTL sims running){R}")
    else:
        reasons = ", ".join(status["host_busy_reasons"])
        lines.append(f"  {B}HOST  :{R} {B}{C}ACTIVE{R}  {Y}({reasons}){R}")

    # 2. Board hardware (USB/Serial + UDP)
    hw = status["hardware"]
    bridges = hw["usb_bridges"]
    ttys = hw["tty_devices"]
    lines.append("")
    lines.append(f"{B}Board Connectivity{R}")
    if bridges:
        for b in bridges:
            ser = f" sn={b['serial']}" if b["serial"] else ""
            lines.append(
                f"  USB   : {G}attached{R} — {b['manufacturer']} {b['product']} "
                f"{D}[{b['vid_pid']}{ser}]{R}"
            )
    else:
        lines.append(f"  USB   : {D}no FTDI/Xilinx JTAG-UART bridge detected{R}")

    if ttys:
        open_map = {s["device"]: s for s in status["open_serial"]}
        tty_parts = []
        for dev in ttys:
            if dev in open_map:
                s = open_map[dev]
                tty_parts.append(f"{RD}{dev} (OPEN pid={s['pid']}){R}")
            else:
                tty_parts.append(f"{G}{dev} (free){R}")
        lines.append(f"  UART  : {', '.join(tty_parts)}")
    else:
        lines.append(f"  UART  : {D}none (/dev/ttyUSB* / /dev/ttyACM*){R}")

    udp = status["udp"]
    if not udp.get("probed"):
        lines.append(f"  UDP   : {D}skipped — {udp.get('skipped_reason', '')}{R}")
    elif udp.get("reachable"):
        ver_name = udp.get("version_name", "unknown")
        ver_hex = udp.get("version_hex", "")
        run_str = f"{G}RUN=1{R}" if udp.get("pl_run_en") else f"{D}RUN=0 (paused){R}"
        cnt_name = udp.get("counter_name", "cnt")
        cnt_val = udp.get("counter", 0)
        rate = udp.get("counter_rate_hz", 0.0)
        tick_str = f"{C}{rate:.0f} Hz{R}" if udp.get("pl_ticking") else f"{D}0 Hz{R}"
        lines.append(
            f"  UDP   : {G}ONLINE{R} ({udp['host']}:{udp['port']}) — "
            f"{B}{ver_name}{R} {D}[{ver_hex}]{R}"
        )
        extra_flags = []
        if udp.get("pl_soft_rst"):
            extra_flags.append(f"{Y}SOFT_RST{R}")
        if udp.get("stream_ovf"):
            extra_flags.append(f"{RD}STREAM_OVF{R}")
        if udp.get("clq_slew_hold"):
            extra_flags.append(f"{Y}CLQ_SLEW_HOLD{R}")
        flag_txt = ("  " + " ".join(extra_flags)) if extra_flags else ""
        lines.append(
            f"          PL {run_str}  │  {cnt_name}={cnt_val:,} ({tick_str}){flag_txt}"
        )
    else:
        lines.append(
            f"  UDP   : {D}unreachable ({udp.get('host')}:{udp.get('port')} — {udp.get('error', 'no reply')}){R}"
        )

    # 3. Active processes grouped by category
    procs = status["processes"]
    groups = [
        ("hw_jtag", "JTAG / Debug Bridge", RD),
        ("hw_hil", "Live Host HIL Clients", RD),
        ("build", "Vivado / Vitis Builds", M),
        ("sim", "RTL Simulations & Model Tests", C),
    ]
    any_proc = any(procs[k] for k, _, _ in groups) or bool(status["open_serial"])
    if any_proc:
        lines.append("")
        lines.append(f"{B}Active Jobs{R}")
        for key, title, col in groups:
            items = procs[key]
            if not items:
                continue
            lines.append(f"  {col}{B}{title}{R}")
            for p in items:
                el = _fmt_elapsed(p["elapsed_s"])
                ram = f"{p['rss_mib']:.0f}M"
                cmd_short = p["cmd"] if len(p["cmd"]) <= 88 else p["cmd"][:85] + "..."
                lines.append(
                    f"    PID {p['pid']:<7d} {col}{el:>7s}{R}  {D}{ram:>6s}{R}  {B}{p['label']}{R}"
                )
                lines.append(f"      {D}{cmd_short}{R}")
        if status["open_serial"]:
            lines.append(f"  {RD}{B}Open Serial Port Handles{R}")
            for s in status["open_serial"]:
                el = _fmt_elapsed(s["elapsed_s"])
                cmd_short = s["cmd"] if len(s["cmd"]) <= 88 else s["cmd"][:85] + "..."
                lines.append(f"    {s['device']}  PID {s['pid']} ({el})  {D}{cmd_short}{R}")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check ZUBoard 1CG hardware, Vivado/Vitis builds, and Verilator/cocotb sims."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"ZUBoard IP (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"UDP port (default: {DEFAULT_PORT})")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="UDP timeout in seconds")
    parser.add_argument("--no-probe", action="store_true", help="Skip UDP probe (local /proc + /sys only)")
    parser.add_argument("--force-probe", action="store_true", help="Probe UDP even if board is busy")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    parser.add_argument(
        "--watch",
        nargs="?",
        const=2.0,
        type=float,
        metavar="SEC",
        help="Refresh continuously every SEC seconds (default: 2.0)",
    )
    parser.add_argument(
        "--exit-code",
        action="store_true",
        help="Return 0=all idle, 1=host busy (board safe), 2=board busy",
    )
    args = parser.parse_args()

    use_color = sys.stdout.isatty() and not args.no_color and not args.json

    def run_once() -> dict[str, Any]:
        st = collect_status(
            host=args.host,
            port=args.port,
            timeout=args.timeout,
            do_probe=not args.no_probe,
            force_probe=args.force_probe,
        )
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            print(render_report(st, use_color=use_color))
        return st

    if args.watch is not None:
        interval = max(0.3, float(args.watch))
        try:
            while True:
                if sys.stdout.isatty() and not args.json:
                    sys.stdout.write("\033[2J\033[H")
                    sys.stdout.flush()
                run_once()
                if not args.json:
                    dim = "\033[2m" if use_color else ""
                    rst = "\033[0m" if use_color else ""
                    print(f"\n{dim}Refreshing every {interval:.1f}s — Ctrl+C to quit{rst}")
                time.sleep(interval)
        except KeyboardInterrupt:
            return 0

    st = run_once()
    if args.exit_code:
        if st["board_busy"]:
            return 2
        if st["host_busy"]:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
