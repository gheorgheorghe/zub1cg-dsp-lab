"""Differential Parity, ABI, Zero-Heap & ARM R5F Cross-Compile Suite for Pillar 1.

Verifies the zero-malloc single-precision C99 Cortex-R5F Flight Computer
(`sw/r5f_realtime/src/r5f_gnc_flight_computer.h/.c`) against the Python reference
stack in `host/gnc_closed_loop.py` and the LPDDR4 mailbox ABI in
`sw/common/imu_nav_mailbox.h`.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from host.gnc_closed_loop import (
    BOOSTER_BLACKOUT_END_NOM_S,
    BOOSTER_BLACKOUT_START_S,
    BOOSTER_RADALT_LOCK_M,
    AeroGridfinTVCPlant,
    CascadedBendingNotch,
    InnovationClampedNavFilter,
    build_booster_rtls_aero_truth,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FC_SRC = REPO_ROOT / "sw" / "r5f_realtime" / "src" / "r5f_gnc_flight_computer.c"
FC_HDR = REPO_ROOT / "sw" / "r5f_realtime" / "src" / "r5f_gnc_flight_computer.h"
RUNNER_SRC = REPO_ROOT / "sw" / "r5f_realtime" / "src" / "imu_nav_runner.c"
MAILBOX_HDR = REPO_ROOT / "sw" / "common" / "imu_nav_mailbox.h"

VITIS_ARMR5_BIN = Path("/tools/Xilinx/Vitis/2024.2/gnu/armr5/lin/gcc-arm-none-eabi/bin")
FORBIDDEN_HEAP_RE = re.compile(r"\b(?:malloc|calloc|realloc|free)\b")

R5F_GNC_ESKF_DIM = 15
R5F_GNC_RING_LEN = 32


class R5FBiquadNotch(ctypes.Structure):
    _fields_ = [
        ("b0", ctypes.c_float),
        ("b1", ctypes.c_float),
        ("b2", ctypes.c_float),
        ("a1", ctypes.c_float),
        ("a2", ctypes.c_float),
        ("z1", ctypes.c_float * 3),
        ("z2", ctypes.c_float * 3),
    ]


class R5FCascadedNotch(ctypes.Structure):
    _fields_ = [
        ("stage", R5FBiquadNotch * 2),
        ("fs_hz", ctypes.c_float),
        ("f1_hz", ctypes.c_float),
        ("q1", ctypes.c_float),
        ("f2_hz", ctypes.c_float),
        ("q2", ctypes.c_float),
    ]


class R5FNavParams(ctypes.Structure):
    _fields_ = [
        ("huber_k", ctypes.c_float),
        ("anneal_r0", ctypes.c_float),
        ("anneal_tau_s", ctypes.c_float),
        ("accel_noise_mps2", ctypes.c_float),
        ("arw_dps_sqrt_hz", ctypes.c_float),
        ("rrw_dps_sqrt_s", ctypes.c_float),
        ("ba0_std", ctypes.c_float),
        ("bg0_std", ctypes.c_float),
        ("aiding_decim", ctypes.c_uint32),
        ("use_innovation_clamp", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 3),
    ]


class R5FNavClamped(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.c_float * 3),
        ("v", ctypes.c_float * 3),
        ("R", ctypes.c_float * 9),
        ("ba", ctypes.c_float * 3),
        ("bg", ctypes.c_float * 3),
        ("P", (ctypes.c_float * R5F_GNC_ESKF_DIM) * R5F_GNC_ESKF_DIM),
        ("tmp_a", (ctypes.c_float * R5F_GNC_ESKF_DIM) * R5F_GNC_ESKF_DIM),
        ("f_buf", (ctypes.c_float * 3) * R5F_GNC_RING_LEN),
        ("w_buf", (ctypes.c_float * 3) * R5F_GNC_RING_LEN),
        ("buf_head", ctypes.c_uint32),
        ("buf_count", ctypes.c_uint32),
        ("params", R5FNavParams),
        ("step_count", ctypes.c_uint32),
        ("in_blackout", ctypes.c_uint8),
        ("radalt_locked", ctypes.c_uint8),
        ("last_clamp_active", ctypes.c_uint8),
        ("last_reacq_active", ctypes.c_uint8),
        ("reacq_events", ctypes.c_uint32),
        ("gnss_reacq_timer_s", ctypes.c_float),
        ("radalt_reacq_timer_s", ctypes.c_float),
        ("last_d_mahal", ctypes.c_float),
        ("max_d_mahal", ctypes.c_float),
        ("last_clamp_scale", ctypes.c_float),
        ("last_step_jump_m", ctypes.c_float),
        ("max_reacq_step_m", ctypes.c_float),
        ("last_q_mult", ctypes.c_float),
        ("last_r_mult", ctypes.c_float),
    ]


class R5FGncFcConfig(ctypes.Structure):
    _fields_ = [
        ("pad_pos", ctypes.c_float * 3),
        ("mass_dry_kg", ctypes.c_float),
        ("mass_prop0_kg", ctypes.c_float),
        ("isp_s", ctypes.c_float),
        ("t_max_mps2", ctypes.c_float),
        ("t_min_mps2", ctypes.c_float),
        ("cda_m2", ctypes.c_float),
        ("cl_max_m2", ctypes.c_float),
        ("max_aoa_deg", ctypes.c_float),
        ("qbar_glide_pa", ctypes.c_float),
        ("blend_top_m", ctypes.c_float),
        ("blend_bot_m", ctypes.c_float),
        ("max_gimbal_deg", ctypes.c_float),
        ("max_gimbal_rate_dps", ctypes.c_float),
        ("max_fin_deg", ctypes.c_float),
        ("kr_att", ctypes.c_float),
        ("kw_rate", ctypes.c_float),
        ("max_alpha", ctypes.c_float),
        ("notch_fs_hz", ctypes.c_float),
        ("notch_f1_hz", ctypes.c_float),
        ("notch_q1", ctypes.c_float),
        ("notch_f2_hz", ctypes.c_float),
        ("notch_q2", ctypes.c_float),
        ("aero_glide_enabled", ctypes.c_uint8),
        ("flex_notch_enabled", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 2),
        ("nav", R5FNavParams),
    ]


class R5FGncFcInput(ctypes.Structure):
    _fields_ = [
        ("dt_s", ctypes.c_float),
        ("t_cur_s", ctypes.c_float),
        ("mass_prop_kg", ctypes.c_float),
        ("w_meas_rads", ctypes.c_float * 3),
        ("f_meas_mps2", ctypes.c_float * 3),
        ("gnss_pos_m", ctypes.c_float * 3),
        ("radalt_m", ctypes.c_float),
        ("raddop_vz_mps", ctypes.c_float),
        ("R_ref", ctypes.c_float * 9),
        ("w_ref_rads", ctypes.c_float * 3),
        ("gnss_valid", ctypes.c_uint8),
        ("radalt_valid", ctypes.c_uint8),
        ("raddop_valid", ctypes.c_uint8),
        ("use_external_nav", ctypes.c_uint8),
        ("notch_enabled", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 3),
        ("ext_p_hat", ctypes.c_float * 3),
        ("ext_v_hat", ctypes.c_float * 3),
        ("ext_R_hat", ctypes.c_float * 9),
    ]


class R5FGncFcOutput(ctypes.Structure):
    _fields_ = [
        ("throttle", ctypes.c_float),
        ("t_cmd_mps2", ctypes.c_float),
        ("gimbal_y_rad", ctypes.c_float),
        ("gimbal_z_rad", ctypes.c_float),
        ("tvc_gimbal_deg", ctypes.c_float),
        ("tvc_rate_cmd_dps", ctypes.c_float),
        ("gridfin_y_rad", ctypes.c_float),
        ("gridfin_z_rad", ctypes.c_float),
        ("fin_defl_deg", ctypes.c_float),
        ("w_aero_auth", ctypes.c_float),
        ("w_tvc_auth", ctypes.c_float),
        ("alpha_cmd", ctypes.c_float * 3),
        ("w_notched", ctypes.c_float * 3),
        ("p_hat", ctypes.c_float * 3),
        ("v_hat", ctypes.c_float * 3),
        ("R_hat", ctypes.c_float * 9),
        ("mahalanobis_d", ctypes.c_float),
        ("clamp_scale", ctypes.c_float),
        ("step_jump_m", ctypes.c_float),
        ("q_mult", ctypes.c_float),
        ("r_mult", ctypes.c_float),
        ("phase", ctypes.c_uint32),
        ("phase_flags", ctypes.c_uint32),
        ("notch_attenuation_flag", ctypes.c_uint8),
        ("clamp_active", ctypes.c_uint8),
        ("reacq_active", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


class R5FGncFc(ctypes.Structure):
    _fields_ = [
        ("cfg", R5FGncFcConfig),
        ("notch", R5FCascadedNotch),
        ("nav", R5FNavClamped),
        ("tvc_gimbal_cmd_prev_deg", ctypes.c_float),
        ("max_tvc_rate_cmd_dps", ctypes.c_float),
        ("gridfin_glide_s", ctypes.c_float),
        ("step_count", ctypes.c_uint32),
        ("last_phase", ctypes.c_uint32),
        ("initialized", ctypes.c_uint32),
    ]


def _find_armr5_tool(name: str) -> str | None:
    on_path = shutil.which(name)
    if on_path:
        return on_path
    candidate = VITIS_ARMR5_BIN / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def _compile_fc_so(out_dir: Path) -> Path:
    so_path = out_dir / "libr5f_gnc_fc.so"
    cmd = [
        "gcc",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-std=c99",
        "-O3",
        "-shared",
        "-fPIC",
        str(FC_SRC),
        "-lm",
        "-o",
        str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"gcc build failed:\n{res.stderr}"
    return so_path


def _load_fc_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.r5f_cascaded_notch_init.argtypes = [
        ctypes.POINTER(R5FCascadedNotch),
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.r5f_cascaded_notch_init.restype = None

    lib.r5f_cascaded_notch_step.argtypes = [
        ctypes.POINTER(R5FCascadedNotch),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.r5f_cascaded_notch_step.restype = None

    lib.r5f_gnc_notch_init.argtypes = lib.r5f_cascaded_notch_init.argtypes
    lib.r5f_gnc_notch_init.restype = None
    lib.r5f_gnc_notch_step.argtypes = lib.r5f_cascaded_notch_step.argtypes
    lib.r5f_gnc_notch_step.restype = None

    lib.r5f_nav_clamped_init.argtypes = [
        ctypes.POINTER(R5FNavClamped),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(R5FNavParams),
    ]
    lib.r5f_nav_clamped_init.restype = None

    lib.r5f_nav_clamped_step.argtypes = [
        ctypes.POINTER(R5FNavClamped),
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
    ]
    lib.r5f_nav_clamped_step.restype = None

    lib.r5f_gnc_fc_default_config.argtypes = [ctypes.POINTER(R5FGncFcConfig)]
    lib.r5f_gnc_fc_default_config.restype = None

    lib.r5f_gnc_fc_init.argtypes = [
        ctypes.POINTER(R5FGncFc),
        ctypes.POINTER(R5FGncFcConfig),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.r5f_gnc_fc_init.restype = None

    lib.r5f_gnc_fc_step.argtypes = [
        ctypes.POINTER(R5FGncFc),
        ctypes.POINTER(R5FGncFcInput),
        ctypes.POINTER(R5FGncFcOutput),
    ]
    lib.r5f_gnc_fc_step.restype = None
    return lib


@pytest.fixture(scope="module")
def fc_lib(tmp_path_factory: pytest.TempPathFactory) -> tuple[ctypes.CDLL, Path]:
    out_dir = tmp_path_factory.mktemp("r5f_gnc_fc")
    so_path = _compile_fc_so(out_dir)
    return _load_fc_lib(so_path), so_path


def _f3(vec: np.ndarray) -> ctypes.Array[ctypes.c_float]:
    arr = (ctypes.c_float * 3)()
    arr[0] = float(vec[0])
    arr[1] = float(vec[1])
    arr[2] = float(vec[2])
    return arr


def _f9(mat: np.ndarray) -> ctypes.Array[ctypes.c_float]:
    flat = np.asarray(mat, dtype=np.float32).reshape(9)
    arr = (ctypes.c_float * 9)()
    for i in range(9):
        arr[i] = float(flat[i])
    return arr


def test_zero_heap_symbols_and_host_syntax_check(fc_lib: tuple[ctypes.CDLL, Path]) -> None:
    """Ensure zero dynamic allocation symbols in compiled .so and clean host syntax on imu_nav_runner.c."""
    _, so_path = fc_lib
    nm_res = subprocess.run(["nm", "-u", str(so_path)], capture_output=True, text=True, check=True)
    bad = [line for line in nm_res.stdout.splitlines() if FORBIDDEN_HEAP_RE.search(line)]
    assert not bad, f"Forbidden heap symbols found in {so_path}:\n{bad}"

    # Verify zero heap references inside FC header/source text too
    for src in (FC_HDR, FC_SRC):
        txt = src.read_text()
        assert not re.search(r"\b(?:malloc|calloc|realloc|free)\s*\(", txt), f"Heap call in {src}"

    # Verify imu_nav_runner.c passes strict C99 host syntax check with -Werror
    res = subprocess.run(
        [
            "gcc",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c99",
            "-O2",
            "-DR5F_GNC_HOST_TEST",
            f"-I{REPO_ROOT / 'sw' / 'common'}",
            f"-I{REPO_ROOT / 'sw' / 'r5f_realtime' / 'src'}",
            "-fsyntax-only",
            str(RUNNER_SRC),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"imu_nav_runner.c syntax check failed:\n{res.stderr}"


def test_lpddr4_mailbox_abi_sizes_and_offsets(tmp_path: Path) -> None:
    """Verify exact C sizeof(imu_nav_cmd_t)==128, sizeof(imu_nav_mailbox_t)==256 & GNC offsets."""
    stub_dir = tmp_path / "bsp_stub"
    stub_dir.mkdir()
    (stub_dir / "xil_cache.h").write_text(
        "#ifndef XIL_CACHE_H\n#define XIL_CACHE_H\n"
        "#include <stdint.h>\ntypedef uintptr_t INTPTR;\n"
        "static inline void Xil_DCacheFlushRange(INTPTR a, unsigned int l){(void)a;(void)l;}\n"
        "static inline void Xil_DCacheInvalidateRange(INTPTR a, unsigned int l){(void)a;(void)l;}\n"
        "#endif\n"
    )
    probe_c = tmp_path / "abi_probe.c"
    probe_bin = tmp_path / "abi_probe"
    probe_c.write_text(
        """
#include <stddef.h>
#include <stdio.h>
#include "imu_nav_mailbox.h"

int main(void) {
    printf("cmd_size=%zu\\n", sizeof(imu_nav_cmd_t));
    printf("mb_size=%zu\\n", sizeof(imu_nav_mailbox_t));
    printf("flag_gnc=%u\\n", (unsigned)IMU_NAV_FLAG_GNC_FC_EN);
    printf("flag_notch=%u\\n", (unsigned)IMU_NAV_FLAG_FLEX_NOTCH_EN);
    printf("gnc_magic_val=%u\\n", (unsigned)IMU_GNC_MAGIC);
    printf("off_gnc_magic=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_magic));
    printf("off_step_last=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_step_us_last));
    printf("off_step_max=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_step_us_max));
    printf("off_throttle=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_throttle));
    printf("off_gimbal_y=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_gimbal_y_rad));
    printf("off_gimbal_z=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_gimbal_z_rad));
    printf("off_gridfin_y=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_gridfin_y_rad));
    printf("off_gridfin_z=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_gridfin_z_rad));
    printf("off_mahal=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_mahalanobis_d));
    printf("off_phase_flags=%zu\\n", offsetof(imu_nav_mailbox_t, gnc_phase_flags));
    printf("off_seq_end=%zu\\n", offsetof(imu_nav_mailbox_t, seq_end));
    return 0;
}
"""
    )
    res = subprocess.run(
        [
            "gcc",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c99",
            f"-I{stub_dir}",
            f"-I{REPO_ROOT / 'sw' / 'common'}",
            str(probe_c),
            "-o",
            str(probe_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"ABI probe compile failed:\n{res.stderr}"
    out = subprocess.run([str(probe_bin)], capture_output=True, text=True, check=True).stdout
    kv = dict(line.split("=", 1) for line in out.strip().splitlines())
    assert int(kv["cmd_size"]) == 128
    assert int(kv["mb_size"]) == 256
    assert int(kv["flag_gnc"]) == (1 << 9)
    assert int(kv["flag_notch"]) == (1 << 10)
    assert int(kv["gnc_magic_val"]) == 0x474E4335
    assert int(kv["off_gnc_magic"]) == 0xD0
    assert int(kv["off_step_last"]) == 0xD4
    assert int(kv["off_step_max"]) == 0xD8
    assert int(kv["off_throttle"]) == 0xDC
    assert int(kv["off_gimbal_y"]) == 0xE0
    assert int(kv["off_gimbal_z"]) == 0xE4
    assert int(kv["off_gridfin_y"]) == 0xE8
    assert int(kv["off_gridfin_z"]) == 0xEC
    assert int(kv["off_mahal"]) == 0xF0
    assert int(kv["off_phase_flags"]) == 0xF4
    assert int(kv["off_seq_end"]) == 0xFC


def test_cascaded_notch_chirp_parity_and_rejection(fc_lib: tuple[ctypes.CDLL, Path]) -> None:
    """Verify standalone 14.2/23.8 Hz C99 notch matches Python (<1e-4 rad/s) and rejects >25 dB."""
    lib, _ = fc_lib
    fs = 100.0
    n = 1500
    t = np.arange(n, dtype=np.float64) / fs
    f_chirp = 0.5 + (35.0 - 0.5) * (t / t[-1])
    sig = np.column_stack(
        [
            0.8 * np.sin(2.0 * math.pi * f_chirp * t) + 0.5 * np.sin(2.0 * math.pi * 14.2 * t),
            0.6 * np.cos(2.0 * math.pi * f_chirp * t + 0.3) + 0.5 * np.cos(2.0 * math.pi * 23.8 * t),
            0.4 * np.sin(2.0 * math.pi * 1.2 * t),
        ]
    )

    # 1. Exact parity against Python CascadedBendingNotch (matching Q=4.0, 4.5)
    py_notch = CascadedBendingNotch(fs_hz=fs, freqs_hz=(14.2, 23.8), q_factors=(4.0, 4.5))
    c_notch = R5FCascadedNotch()
    lib.r5f_cascaded_notch_init(ctypes.byref(c_notch), fs, 14.2, 4.0, 23.8, 4.5)

    max_err = 0.0
    out_v = (ctypes.c_float * 3)()
    for k in range(n):
        y_py = py_notch.step(sig[k])
        in_v = _f3(sig[k])
        lib.r5f_cascaded_notch_step(ctypes.byref(c_notch), in_v, out_v, 1)
        y_c = np.array([out_v[0], out_v[1], out_v[2]], dtype=np.float64)
        max_err = max(max_err, float(np.max(np.abs(y_c - y_py))))
    assert max_err < 1e-4, f"Notch chirp max error {max_err:.3e} >= 1e-4 rad/s"

    # 2. Stopband rejection > 25 dB at 14.2 Hz and 23.8 Hz for default R5F Q=(8.0, 10.0)
    for f0 in (14.2, 23.8):
        lib.r5f_gnc_notch_init(ctypes.byref(c_notch), fs, 14.2, 8.0, 23.8, 10.0)
        ns = 2000
        ts = np.arange(ns, dtype=np.float64) / fs
        tone = np.sin(2.0 * math.pi * f0 * ts)
        y_out = np.zeros(ns, dtype=np.float64)
        for k in range(ns):
            in_v = _f3(np.array([tone[k], 0.0, 0.0]))
            lib.r5f_gnc_notch_step(ctypes.byref(c_notch), in_v, out_v, 1)
            y_out[k] = float(out_v[0])
        # Measure steady-state tail RMS (last 500 samples)
        in_rms = float(np.sqrt(np.mean(tone[-500:] ** 2)))
        out_rms = float(np.sqrt(np.mean(y_out[-500:] ** 2)))
        rej_db = 20.0 * math.log10(max(in_rms, 1e-12) / max(out_rms, 1e-12))
        assert rej_db > 25.0, f"Rejection at {f0} Hz was {rej_db:.2f} dB <= 25 dB"

    # 3. NaN/Inf resilience & extreme ±100 rad/s BIBO check
    nan_in = (ctypes.c_float * 3)(float("nan"), float("inf"), -100.0)
    lib.r5f_gnc_notch_step(ctypes.byref(c_notch), nan_in, out_v, 1)
    assert all(math.isfinite(out_v[i]) for i in range(3))


def test_nav_huber_clamp_and_vertical_only_radalt(fc_lib: tuple[ctypes.CDLL, Path]) -> None:
    """Verify Huber d_M>3 clamping, post-blackout annealing, and vertical-only RadAlt decoupling."""
    lib, _ = fc_lib
    params = R5FNavParams(
        huber_k=3.0,
        anneal_r0=16.0,
        anneal_tau_s=2.4,
        accel_noise_mps2=0.05,
        arw_dps_sqrt_hz=0.005,
        rrw_dps_sqrt_s=1e-5,
        ba0_std=0.002,
        bg0_std=3e-5,
        aiding_decim=2,
        use_innovation_clamp=1,
    )
    nav = R5FNavClamped()
    p0 = np.array([0.0, 0.0, 2500.0], dtype=np.float32)
    v0 = np.array([10.0, -5.0, -80.0], dtype=np.float32)
    R0 = np.eye(3, dtype=np.float32)
    lib.r5f_nav_clamped_init(ctypes.byref(nav), _f3(p0), _f3(v0), _f9(R0), ctypes.byref(params))

    w0 = _f3(np.zeros(3))
    f0 = _f3(np.array([0.0, 0.0, 9.80665]))
    # Trigger blackout for 3 steps (so step_count=4 is even and applies GNSS update immediately)
    for _ in range(3):
        lib.r5f_nav_clamped_step(ctypes.byref(nav), 0.1, w0, f0, None, 0, 0.0, 0, 0.0, 0)
    assert nav.in_blackout == 1

    # Re-acquire with large 500 m outlier -> Huber clamp & annealing must engage and bound jump
    gnss_bad = _f3(np.array([500.0, 0.0, 2500.0]))
    lib.r5f_nav_clamped_step(ctypes.byref(nav), 0.1, w0, f0, gnss_bad, 1, 0.0, 0, 0.0, 0)
    assert nav.in_blackout == 0
    assert nav.reacq_events >= 1
    assert nav.last_d_mahal > 3.0
    assert nav.last_clamp_active == 1
    assert nav.last_clamp_scale < 1.0
    assert nav.last_step_jump_m <= 45.01

    # Inject artificial horizontal-vertical cross-covariance and apply huge RadAlt step:
    # vertical_only MUST keep dx[0..1] == 0 and dv[0..1] == 0!
    nav.P[0][2] = 50.0
    nav.P[2][0] = 50.0
    nav.P[1][2] = -30.0
    nav.P[2][1] = -30.0
    nav.P[3][2] = 5.0
    nav.P[2][3] = 5.0
    # Step 1 (odd step_count -> propagate only) to record baseline
    lib.r5f_nav_clamped_step(ctypes.byref(nav), 0.1, w0, f0, None, 0, 0.0, 0, 0.0, 0)
    px_pre, py_pre = float(nav.p[0]), float(nav.p[1])
    vx_pre, vy_pre = float(nav.v[0]), float(nav.v[1])
    # Next step triggers RadAlt update (even step_count)
    lib.r5f_nav_clamped_step(ctypes.byref(nav), 0.1, w0, f0, None, 0, 1200.0, 1, -20.0, 1)
    assert abs(float(nav.p[0]) - (px_pre + vx_pre * 0.1)) < 0.05
    assert abs(float(nav.p[1]) - (py_pre + vy_pre * 0.1)) < 0.05


def test_booster_rtls_3001_step_closed_loop_parity(fc_lib: tuple[ctypes.CDLL, Path]) -> None:
    """Full 3,001-step Booster RTLS differential parity: C99 FC vs Python reference."""
    lib, _ = fc_lib
    truth = build_booster_rtls_aero_truth(duration_s=300.0, fs_hz=10.0)
    n = len(truth["t"])
    assert n == 3001
    dt = 0.1

    tier_cfg = {
        "accel_noise_mps2": 0.02,
        "arw_dps_sqrt_hz": 0.004,
        "rrw_dps_sqrt_s": 1e-5,
    }
    p0 = truth["pos_w"][0].copy()
    v0 = truth["vel_w"][0].copy()
    R0 = truth["R_wb"][0].copy()
    pad_pos = truth["pad_pos"].copy()

    py_nav = InnovationClampedNavFilter(p0, v0, R0, "stage1_v4_selfcal")
    py_plant = AeroGridfinTVCPlant(truth, k0=0, aero_glide_enabled=True, enable_flex_dynamics=False)
    py_notch = CascadedBendingNotch(fs_hz=100.0, freqs_hz=(14.2, 23.8), q_factors=(8.0, 10.0))

    cfg = R5FGncFcConfig()
    lib.r5f_gnc_fc_default_config(ctypes.byref(cfg))
    for i in range(3):
        cfg.pad_pos[i] = float(pad_pos[i])
    cfg.notch_fs_hz = 100.0
    cfg.notch_f1_hz = 14.2
    cfg.notch_q1 = 8.0
    cfg.notch_f2_hz = 23.8
    cfg.notch_q2 = 10.0
    cfg.aero_glide_enabled = 1
    cfg.flex_notch_enabled = 1
    cfg.nav.huber_k = 3.0
    cfg.nav.anneal_r0 = 16.0
    cfg.nav.anneal_tau_s = 2.4
    cfg.nav.accel_noise_mps2 = tier_cfg["accel_noise_mps2"]
    cfg.nav.arw_dps_sqrt_hz = tier_cfg["arw_dps_sqrt_hz"]
    cfg.nav.rrw_dps_sqrt_s = tier_cfg["rrw_dps_sqrt_s"]
    cfg.nav.ba0_std = 0.002
    cfg.nav.bg0_std = 3e-5
    cfg.nav.aiding_decim = 2
    cfg.nav.use_innovation_clamp = 1

    fc = R5FGncFc()
    lib.r5f_gnc_fc_init(ctypes.byref(fc), ctypes.byref(cfg), _f3(p0), _f3(v0), _f9(R0))

    fc_notched = R5FGncFc()
    lib.r5f_gnc_fc_init(ctypes.byref(fc_notched), ctypes.byref(cfg), _f3(p0), _f3(v0), _f9(R0))
    c_out_n = R5FGncFcOutput()

    rng = np.random.default_rng(42)
    max_throttle_err = 0.0
    max_gimbal_err_deg = 0.0
    max_notch_err = 0.0
    step_times_us: list[float] = []

    c_in = R5FGncFcInput()
    c_out = R5FGncFcOutput()

    for k in range(n):
        tk = float(truth["t"][k])
        in_blackout = BOOSTER_BLACKOUT_START_S <= tk <= BOOSTER_BLACKOUT_END_NOM_S
        w_meas = truth["w_b"][k] + rng.normal(0.0, 0.0005, size=3)
        f_meas = truth["f_b"][k] + rng.normal(0.0, 0.02, size=3)
        gnss_pos = None if in_blackout else (truth["pos_w"][k] + rng.normal(0.0, 0.6, size=3))
        alt_true = float(truth["pos_w"][k, 2] - pad_pos[2])
        radalt_m = (alt_true + float(rng.normal(0.0, 1.5))) if alt_true <= BOOSTER_RADALT_LOCK_M else None
        raddop_vz = (float(truth["vel_w"][k, 2]) + float(rng.normal(0.0, 0.4))) if radalt_m is not None else None

        # Python reference nav + notch + AeroGridfinTVCPlant control
        nav_py = py_nav.step(dt, w_meas, f_meas, tier_cfg, gnss_pos, radalt_m, raddop_vz, True)
        w_notch_py = py_notch.step(w_meas)
        mass_prop_k = float(truth["mass_prop_hist"][k])
        py_plant.mass_prop = mass_prop_k
        _ = py_plant.step(
            dt,
            truth["pos_w"][k],
            truth["vel_w"][k],
            truth["acc_w"][k],
            truth["R_wb"][k],
            truth["w_b"][k],
            nav_py["p"],
            nav_py["v"],
            nav_py["R"],
            w_meas,  # match un-flexed AeroGridfinTVCPlant rate feedback
            tk,
            float(truth["t"][-1]),
        )

        # C99 Flight Computer step (apples-to-apples un-notched rate for guidance parity)
        c_in.dt_s = dt
        c_in.t_cur_s = tk
        c_in.mass_prop_kg = mass_prop_k
        for i in range(3):
            c_in.w_meas_rads[i] = float(w_meas[i])
            c_in.f_meas_mps2[i] = float(f_meas[i])
            c_in.gnss_pos_m[i] = float(gnss_pos[i]) if gnss_pos is not None else 0.0
            c_in.w_ref_rads[i] = float(truth["w_b"][k, i])
        c_in.radalt_m = float(radalt_m) if radalt_m is not None else 0.0
        c_in.raddop_vz_mps = float(raddop_vz) if raddop_vz is not None else 0.0
        R_ref_flat = truth["R_wb"][k].reshape(9)
        for i in range(9):
            c_in.R_ref[i] = float(R_ref_flat[i])
        c_in.gnss_valid = 1 if gnss_pos is not None else 0
        c_in.radalt_valid = 1 if radalt_m is not None else 0
        c_in.raddop_valid = 1 if raddop_vz is not None else 0
        c_in.use_external_nav = 0
        c_in.notch_enabled = 0

        lib.r5f_gnc_fc_step(ctypes.byref(fc), ctypes.byref(c_in), ctypes.byref(c_out))

        # Full pipeline (nav + 14.2/23.8 Hz cascaded notch + guidance) timed end-to-end
        c_in.notch_enabled = 1
        t0 = time.perf_counter_ns()
        lib.r5f_gnc_fc_step(ctypes.byref(fc_notched), ctypes.byref(c_in), ctypes.byref(c_out_n))
        t1 = time.perf_counter_ns()
        step_times_us.append((t1 - t0) / 1000.0)

        w_notch_c = np.array([c_out_n.w_notched[0], c_out_n.w_notched[1], c_out_n.w_notched[2]], dtype=np.float64)
        max_notch_err = max(max_notch_err, float(np.max(np.abs(w_notch_c - w_notch_py))))

        if not py_plant.terminated:
            thr_py = float(py_plant.throttle_pct) / 100.0
            gim_py = float(py_plant.tvc_gimbal_deg)
            max_throttle_err = max(max_throttle_err, abs(float(c_out.throttle) - thr_py))
            max_gimbal_err_deg = max(max_gimbal_err_deg, abs(float(c_out.tvc_gimbal_deg) - gim_py))

    mean_us = float(np.mean(step_times_us))
    p95_us = float(np.percentile(step_times_us, 95))
    max_us = float(np.max(step_times_us))
    print(
        f"\n[Pillar 1 Parity] 3001-step RTLS: "
        f"max_throttle_err={max_throttle_err:.6f}, "
        f"max_gimbal_err={max_gimbal_err_deg:.4f} deg, "
        f"max_notch_err={max_notch_err:.3e} rad/s | "
        f"host C99 step: mean={mean_us:.2f} us, p95={p95_us:.2f} us, max={max_us:.2f} us"
    )
    assert max_notch_err < 1e-3, f"Notch parity error {max_notch_err:.3e} >= 1e-3 rad/s"
    assert max_throttle_err < 0.002, f"Throttle parity error {max_throttle_err:.6f} >= 0.002"
    assert max_gimbal_err_deg < 0.2, f"Gimbal parity error {max_gimbal_err_deg:.4f} deg >= 0.2 deg"


def test_armr5_cross_compile_and_footprint(tmp_path: Path) -> None:
    """Cross-compile for Cortex-R5F VFPv3-D16 via Vitis 2024.2 when toolchain is present."""
    arm_gcc = _find_armr5_tool("armr5-none-eabi-gcc")
    arm_size = _find_armr5_tool("armr5-none-eabi-size")
    arm_nm = _find_armr5_tool("armr5-none-eabi-nm")
    if arm_gcc is None or arm_size is None or arm_nm is None:
        pytest.skip("Vitis 2024.2 armr5-none-eabi toolchain not installed")

    fc_obj = tmp_path / "r5f_gnc_flight_computer.o"
    res = subprocess.run(
        [
            arm_gcc,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c99",
            "-O3",
            "-mcpu=cortex-r5",
            "-mfpu=vfpv3-d16",
            "-mfloat-abi=hard",
            f"-I{REPO_ROOT / 'sw' / 'common'}",
            f"-I{REPO_ROOT / 'sw' / 'r5f_realtime' / 'src'}",
            "-c",
            str(FC_SRC),
            "-o",
            str(fc_obj),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"armr5-none-eabi-gcc failed:\n{res.stderr}"

    size_out = subprocess.run([arm_size, str(fc_obj)], capture_output=True, text=True, check=True).stdout
    print(f"\n[ARM R5F Size]\n{size_out.strip()}")

    nm_out = subprocess.run([arm_nm, "-u", str(fc_obj)], capture_output=True, text=True, check=True).stdout
    bad = [line for line in nm_out.splitlines() if FORBIDDEN_HEAP_RE.search(line)]
    assert not bad, f"Forbidden heap symbols in ARM R5F object:\n{bad}"

    # Also cross-compile imu_nav_runner.c against minimal BSP header stubs
    stub_dir = tmp_path / "bsp_stub"
    stub_dir.mkdir()
    (stub_dir / "xil_cache.h").write_text(
        "#ifndef XIL_CACHE_H\n#define XIL_CACHE_H\n"
        "#include <stdint.h>\ntypedef uintptr_t INTPTR;\n"
        "static inline void Xil_DCacheFlushRange(INTPTR a, unsigned int l){(void)a;(void)l;}\n"
        "static inline void Xil_DCacheInvalidateRange(INTPTR a, unsigned int l){(void)a;(void)l;}\n"
        "#endif\n"
    )
    (stub_dir / "xil_io.h").write_text(
        "#ifndef XIL_IO_H\n#define XIL_IO_H\n#include <stdint.h>\n"
        "static inline uint32_t Xil_In32(uintptr_t a){(void)a;return 0;}\n"
        "static inline void Xil_Out32(uintptr_t a, uint32_t v){(void)a;(void)v;}\n#endif\n"
    )
    (stub_dir / "xiltimer.h").write_text(
        "#ifndef XILTIMER_H\n#define XILTIMER_H\n#include <stdint.h>\n"
        "typedef uint64_t XTime;\nstatic inline void XTime_GetTime(XTime *t){*t=0;}\n#endif\n"
    )
    runner_obj = tmp_path / "imu_nav_runner.o"
    res2 = subprocess.run(
        [
            arm_gcc,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c99",
            "-O2",
            "-mcpu=cortex-r5",
            "-mfpu=vfpv3-d16",
            "-mfloat-abi=hard",
            f"-I{stub_dir}",
            f"-I{REPO_ROOT / 'sw' / 'common'}",
            f"-I{REPO_ROOT / 'sw' / 'r5f_realtime' / 'src'}",
            "-c",
            str(RUNNER_SRC),
            "-o",
            str(runner_obj),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, f"armr5 imu_nav_runner.c failed:\n{res2.stderr}"
    size_r = subprocess.run([arm_size, str(runner_obj)], capture_output=True, text=True, check=True).stdout
    print(f"\n[ARM R5F Runner Size]\n{size_r.strip()}")
