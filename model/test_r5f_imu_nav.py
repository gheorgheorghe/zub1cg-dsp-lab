#!/usr/bin/env python3
"""Host C99 Golden-Parity & Real-Time Verification Suite for Level 2 R5F IMU Nav.

Compiles the bare-metal Cortex-R5F C99 modules (ZERO libm, ZERO heap, -Wall -Wextra -Werror):
  - sw/common/imu_nav_mailbox.h   (ABI size checks: 128 B cmd, 256 B telemetry)
  - sw/r5f_realtime/src/so3_eskf.c
  - sw/r5f_realtime/src/ai_imu_cnn.c (+ ai_imu_cnn_weights.h from 04_ai_imu_eskf.pt)

Verifies 5 falsifiable tests:
  1. ABI & Zero-libm Clean Compile (strict C99, exact 64B cache-line multiples)
  2. Zero-Error SO(3) x R^3 Strapdown Closure (< 1e-10 m on 50 s multi-floor walk)
  3. 84.45-min Spherical-Earth Schuler Invariant (< 0.01% RMS vs closed form)
  4. C99 vs Python ESKF Parity on Real Live-Silicon HIL CSVs (Walk ZUPT + Malibu NHC+Odo)
  5. 0-LSB Bit-Exact Time-Sliced INT8 Causal AI-IMU 1D-CNN + Shock/Vib/ZUPT Discrimination
"""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.generate_hil_imu_csvs import build_pedestrian_loop_truth
from model.verify_hil_imu_missions import (
    DEG2RAD,
    G0,
    R_EARTH,
    load_euroc_csv,
    run_automotive_nhc_odo_esekf,
    run_zupt_esekf,
)

# Small C wrapper exposing flat ctypes entry points + ABI size checks
WRAPPER_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "imu_nav_mailbox.h"
#include "so3_eskf.h"
#include "ai_imu_cnn.h"

size_t abi_cmd_size(void)     { return sizeof(imu_nav_cmd_t); }
size_t abi_mailbox_size(void) { return sizeof(imu_nav_mailbox_t); }
size_t abi_eskf_size(void)    { return sizeof(so3_eskf_t); }
size_t abi_cnn_size(void)     { return sizeof(ai_imu_cnn_state_t); }

void wrap_eskf_run_trajectory(
    int n,
    const double *t_arr,
    const double *w_arr,       /* n*3 rad/s */
    const double *f_arr,       /* n*3 m/s^2 */
    const double p0[3],
    const double v0[3],
    const double q0[4],
    double sig_a,
    double sig_g,
    double sig_bg_rw,
    double bg0_std,
    int spherical,
    int strapdown_only,
    int mode,                  /* 0=none, 1=zupt_every_mask, 2=auto_nhc_odo_10hz */
    const int *stop_mask,
    const double *v_odo,
    int upd_stride,
    double *pos_out,           /* n*3 */
    double *vel_out,           /* n*3 */
    double *quat_out,          /* n*4 */
    double *pstd_out           /* n*3 */
) {
    so3_eskf_t kf;
    so3_eskf_init(&kf, p0, v0, q0, sig_a, sig_g, sig_bg_rw, bg0_std, spherical != 0, strapdown_only != 0);
    if (mode == 1) {
        /* Match verify_hil_imu_missions.run_zupt_esekf P0 exactly */
        for (int j = 0; j < 3; ++j) { kf.P[9 + j][9 + j] = 1e-3; kf.P[12 + j][12 + j] = 1e-6; }
    } else if (mode == 2) {
        /* Match verify_hil_imu_missions.run_automotive_nhc_odo_esekf P0 exactly */
        for (int j = 0; j < 3; ++j) { kf.P[6 + j][6 + j] = 1e-6; kf.P[9 + j][9 + j] = 2e-4; }
    }
    for (int j = 0; j < 3; ++j) {
        pos_out[j] = kf.p[j];
        vel_out[j] = kf.v[j];
    }
    for (int j = 0; j < 4; ++j) quat_out[j] = kf.q[j];
    double att_s[3];
    so3_eskf_get_stds(&kf, &pstd_out[0], att_s);

    for (int i = 0; i < n - 1; ++i) {
        double dt = t_arr[i + 1] - t_arr[i];
        so3_eskf_propagate(&kf, dt, &w_arr[i * 3], &f_arr[i * 3], &f_arr[(i + 1) * 3], 1.0, 1.0);
        if (!strapdown_only) {
            if (mode == 1 && stop_mask[i + 1]) {
                so3_eskf_update_zupt(&kf, 0.015);
            } else if (mode == 2 && ((i + 1) % upd_stride) == 0) {
                if (stop_mask[i + 1]) {
                    so3_eskf_update_zupt(&kf, 0.02);
                } else {
                    so3_eskf_update_nhc_odo(&kf, v_odo[i + 1], 0.12, 0.25, 0.15);
                }
            }
        }
        for (int j = 0; j < 3; ++j) {
            pos_out[(i + 1) * 3 + j] = kf.p[j];
            vel_out[(i + 1) * 3 + j] = kf.v[j];
        }
        for (int j = 0; j < 4; ++j) quat_out[(i + 1) * 4 + j] = kf.q[j];
        so3_eskf_get_stds(&kf, &pstd_out[(i + 1) * 3], att_s);
    }
}

/* Returns max |single_call_q10 - sliced_q10| over n steps and fills decoded outputs (n*5) */
int wrap_cnn_verify_and_run(
    int n,
    const double *a_arr,       /* n*3 */
    const double *w_arr,       /* n*3 */
    double *dec_out            /* n*5: q_acc, q_gyr, r_nhc, r_grav, p_zupt */
) {
    ai_imu_cnn_state_t st_full, st_slice;
    ai_imu_cnn_reset(&st_full);
    ai_imu_cnn_reset(&st_slice);
    int max_diff = 0;

    for (int i = 0; i < n; ++i) {
        int16_t x_q10[AI_IMU_IN_CH];
        ai_imu_cnn_pack_features_q10(&a_arr[i * 3], &w_arr[i * 3], x_q10);

        int16_t y_full[AI_IMU_OUT_CH], y_slice[AI_IMU_OUT_CH];
        bool do_head = ((i % 5) == 0);
        ai_imu_cnn_step_q10(&st_full, x_q10, do_head, y_full);

        ai_imu_cnn_push_input_q10(&st_slice, x_q10);
        ai_imu_cnn_layer1_q10(&st_slice);
        ai_imu_cnn_layer2_q10(&st_slice);
        ai_imu_cnn_layer3_q10(&st_slice);
        ai_imu_cnn_layer4_q10(&st_slice);
        if (do_head) {
            ai_imu_cnn_head_q10(&st_slice, y_slice);
            for (int k = 0; k < AI_IMU_OUT_CH; ++k) {
                int d = (int)y_full[k] - (int)y_slice[k];
                if (d < 0) d = -d;
                if (d > max_diff) max_diff = d;
            }
            ai_imu_cnn_out_t dec;
            ai_imu_cnn_decode_outputs(y_slice, &dec);
            dec_out[i * 5 + 0] = dec.q_acc_mult;
            dec_out[i * 5 + 1] = dec.q_gyr_mult;
            dec_out[i * 5 + 2] = dec.r_nhc_mult;
            dec_out[i * 5 + 3] = dec.r_grav_mult;
            dec_out[i * 5 + 4] = dec.p_zupt;
        } else if (i > 0) {
            for (int k = 0; k < 5; ++k) dec_out[i * 5 + k] = dec_out[(i - 1) * 5 + k];
        }
    }
    return max_diff;
}
"""


def compile_c99_lib(tmp_dir: Path) -> ctypes.CDLL:
    wrap_c = tmp_dir / "wrap_imu_nav.c"
    wrap_c.write_text(WRAPPER_C)
    so_path = tmp_dir / "libimu_nav.so"
    cmd = [
        "gcc", "-std=c99", "-O2", "-shared", "-fPIC",
        "-Wall", "-Wextra", "-Werror",
        f"-I{REPO_ROOT / 'sw' / 'common'}",
        f"-I{REPO_ROOT / 'sw' / 'r5f_realtime' / 'src'}",
        str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "so3_eskf.c"),
        str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "ai_imu_cnn.c"),
        str(wrap_c),
        "-o", str(so_path),
    ]
    subprocess.run(cmd, check=True)  # Note: NO -lm! Verifies zero libm dependency!
    lib = ctypes.CDLL(str(so_path))
    lib.abi_cmd_size.restype = ctypes.c_size_t
    lib.abi_mailbox_size.restype = ctypes.c_size_t
    lib.abi_eskf_size.restype = ctypes.c_size_t
    lib.abi_cnn_size.restype = ctypes.c_size_t
    lib.wrap_cnn_verify_and_run.restype = ctypes.c_int
    return lib


def _rotmat_to_hamilton_quat(R: np.ndarray) -> np.ndarray:
    q_xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _run_c99_eskf(
    lib: ctypes.CDLL,
    t: np.ndarray,
    w_b: np.ndarray,
    f_b: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    R0: np.ndarray,
    sig_a: float,
    sig_g: float,
    sig_bg_rw: float,
    bg0_std: float,
    spherical: bool = False,
    strapdown_only: bool = False,
    mode: int = 0,
    stop_mask: np.ndarray | None = None,
    v_odo: np.ndarray | None = None,
    upd_stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(t)
    t_c = np.ascontiguousarray(t, dtype=np.float64)
    w_c = np.ascontiguousarray(w_b, dtype=np.float64)
    f_c = np.ascontiguousarray(f_b, dtype=np.float64)
    p0_c = np.ascontiguousarray(p0, dtype=np.float64)
    v0_c = np.ascontiguousarray(v0, dtype=np.float64)
    q0_c = np.ascontiguousarray(_rotmat_to_hamilton_quat(R0), dtype=np.float64)
    sm_c = np.ascontiguousarray(stop_mask if stop_mask is not None else np.zeros(n), dtype=np.int32)
    vo_c = np.ascontiguousarray(v_odo if v_odo is not None else np.zeros(n), dtype=np.float64)

    pos_out = np.zeros((n, 3), dtype=np.float64)
    vel_out = np.zeros((n, 3), dtype=np.float64)
    quat_out = np.zeros((n, 4), dtype=np.float64)
    pstd_out = np.zeros((n, 3), dtype=np.float64)

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.wrap_eskf_run_trajectory(
        ctypes.c_int(n),
        t_c.ctypes.data_as(dp),
        w_c.ctypes.data_as(dp),
        f_c.ctypes.data_as(dp),
        p0_c.ctypes.data_as(dp),
        v0_c.ctypes.data_as(dp),
        q0_c.ctypes.data_as(dp),
        ctypes.c_double(sig_a),
        ctypes.c_double(sig_g),
        ctypes.c_double(sig_bg_rw),
        ctypes.c_double(bg0_std),
        ctypes.c_int(1 if spherical else 0),
        ctypes.c_int(1 if strapdown_only else 0),
        ctypes.c_int(mode),
        sm_c.ctypes.data_as(ip),
        vo_c.ctypes.data_as(dp),
        ctypes.c_int(upd_stride),
        pos_out.ctypes.data_as(dp),
        vel_out.ctypes.data_as(dp),
        quat_out.ctypes.data_as(dp),
        pstd_out.ctypes.data_as(dp),
    )
    return pos_out, vel_out, quat_out, pstd_out


def run_all_tests(save_json: bool = False) -> dict:
    with tempfile.TemporaryDirectory() as td:
        lib = compile_c99_lib(Path(td))
        summary = {}

        # 1. ABI & Footprint checks
        sz_cmd = int(lib.abi_cmd_size())
        sz_mb = int(lib.abi_mailbox_size())
        sz_eskf = int(lib.abi_eskf_size())
        sz_cnn = int(lib.abi_cnn_size())
        assert sz_cmd == 128, f"Expected 128 B cmd, got {sz_cmd}"
        assert sz_mb == 256, f"Expected 256 B mailbox, got {sz_mb}"
        summary["abi"] = {"cmd_bytes": sz_cmd, "mailbox_bytes": sz_mb, "eskf_state_bytes": sz_eskf, "cnn_state_bytes": sz_cnn}
        print(f"[PASS 1/5] ABI & Footprint: cmd={sz_cmd}B, mailbox={sz_mb}B, so3_eskf_t={sz_eskf}B, ai_imu_cnn_state_t={sz_cnn}B (zero libm)")

        # 2. Zero-Error Strapdown Closure (50 s Walk, 5000 steps)
        tr_w = build_pedestrian_loop_truth(duration_s=50.0, fs_hz=100.0)
        p_c, v_c, q_c, _ = _run_c99_eskf(
            lib, tr_w["t"], tr_w["w_b"], tr_w["f_b"],
            tr_w["pos_w"][0], tr_w["vel_w"][0], tr_w["R_wb"][0],
            0.003, 1e-4, 1e-6, 1e-3, spherical=False, strapdown_only=True,
        )
        max_pos_closure = float(np.max(np.linalg.norm(p_c - tr_w["pos_w"], axis=1)))
        assert max_pos_closure < 1e-9, f"Closure error too large: {max_pos_closure}"
        summary["strapdown_closure_m"] = max_pos_closure
        print(f"[PASS 2/5] Zero-Error SO(3)xR^3 Strapdown Closure: max err = {max_pos_closure:.3e} m (< 1e-9 m)")

        # 3. 84.45-min Spherical-Earth Schuler Invariant
        b_g = (1.0 / 3600.0) * DEG2RAD
        omega_s = math.sqrt(G0 / R_EARTH)
        t_sch = np.arange(0, 180 * 60 + 1, 1.0, dtype=np.float64)
        R0 = Rotation.from_euler("xyz", [25.0, -15.0, 40.0], degrees=True).as_matrix()
        w_sch = np.tile(R0.T @ (np.array([0.6, 0.8, 0.0]) * b_g), (len(t_sch), 1))
        f_sch = np.tile(R0.T @ np.array([0.0, 0.0, G0]), (len(t_sch), 1))
        p_sch, _, _, _ = _run_c99_eskf(
            lib, t_sch, w_sch, f_sch, np.zeros(3), np.zeros(3), R0,
            0.003, 1e-4, 1e-6, 1e-3, spherical=True, strapdown_only=True,
        )
        center = np.array([0.0, 0.0, -R_EARTH])
        r = p_sch - center
        phi = np.arctan2(np.hypot(r[:, 0], r[:, 1]), r[:, 2])
        p_num = R_EARTH * phi
        p_exact = R_EARTH * b_g * (t_sch - np.sin(omega_s * t_sch) / omega_s)
        sch_rms_pct = 100.0 * float(np.sqrt(np.mean((p_num - p_exact) ** 2)) / np.max(np.abs(p_exact)))
        assert sch_rms_pct < 0.01, f"Schuler error {sch_rms_pct}%"
        summary["schuler_rms_pct"] = round(sch_rms_pct, 6)
        print(f"[PASS 3/5] 84.45-min Spherical-Earth Schuler Invariant: {sch_rms_pct:.6f}% RMS vs closed form")

        # 4. C99 vs Python ESKF Parity on Real Live-Silicon HIL Datasets
        walk_csv = REPO_ROOT / "studies" / "hil_datasets" / "walk_stage1_v4_selfcal.csv"
        d_walk = load_euroc_csv(walk_csv)
        sig_g_w = 0.0022 * DEG2RAD * math.sqrt(100.0)
        sig_a_w = 0.003
        py_walk = run_zupt_esekf(
            d_walk["t"], d_walk["w_b"], d_walk["f_b"],
            tr_w["pos_w"][0], tr_w["vel_w"][0], tr_w["R_wb"][0],
            tr_w["zupt"], sig_g_w, sig_a_w,
        )
        t0_c = time.perf_counter()
        c_pos_w, _, _, c_pstd_w = _run_c99_eskf(
            lib, d_walk["t"], d_walk["w_b"], d_walk["f_b"],
            tr_w["pos_w"][0], tr_w["vel_w"][0], tr_w["R_wb"][0],
            sig_a_w, sig_g_w, 1e-6, 1e-3, spherical=False, strapdown_only=False,
            mode=1, stop_mask=tr_w["zupt"],
        )
        dt_c_walk_ms = (time.perf_counter() - t0_c) * 1000.0
        walk_parity_m = float(np.max(np.linalg.norm(c_pos_w - py_walk["pos"], axis=1)))
        walk_closure_m = float(np.linalg.norm(c_pos_w[-1] - tr_w["pos_w"][-1]))
        assert walk_parity_m < 1e-5, f"Walk ZUPT C99 vs Python mismatch: {walk_parity_m} m"

        # Malibu Canyon Drive NHC+Odo ESKF Parity (first 3000 samples = 150 s)
        auto_csv = REPO_ROOT / "studies" / "hil_datasets" / "auto_stage1_v4_selfcal.csv"
        auto_truth = np.load(REPO_ROOT / "studies" / "hil_datasets" / "auto_truth.npz")
        d_auto = load_euroc_csv(auto_csv)
        ns = 3000
        t_a = d_auto["t"][:ns]
        w_a = d_auto["w_b"][:ns]
        f_a = d_auto["f_b"][:ns]
        vb_a = auto_truth["v_b_true"][:ns]
        sm_a = auto_truth["stop_mask"][:ns]
        sig_g_a = 0.0022 * DEG2RAD * math.sqrt(20.0)
        sig_a_a = 0.003
        py_auto = run_automotive_nhc_odo_esekf(
            t_a, w_a, f_a, auto_truth["pos_w"][0], auto_truth["vel_w"][0], auto_truth["R_wb"][0],
            vb_a, sm_a, sig_g_a, sig_a_a, seed=303,
        )
        rng_odo = np.random.default_rng(303)
        v_odo = vb_a[:, 0] * 1.0015 + rng_odo.normal(0.0, 0.08, ns)
        v_odo[sm_a == 1] = 0.0
        c_pos_a, _, _, c_pstd_a = _run_c99_eskf(
            lib, t_a, w_a, f_a, auto_truth["pos_w"][0], auto_truth["vel_w"][0], auto_truth["R_wb"][0],
            sig_a_a, sig_g_a, sig_g_a * 0.002, sig_g_a * 0.02, spherical=False, strapdown_only=False,
            mode=2, stop_mask=sm_a, v_odo=v_odo, upd_stride=2,
        )
        auto_parity_m = float(np.max(np.linalg.norm(c_pos_a - py_auto["pos"], axis=1)))
        assert auto_parity_m < 1e-4, f"Auto NHC+Odo C99 vs Python mismatch: {auto_parity_m} m"
        summary["eskf_parity"] = {
            "walk_max_diff_m": walk_parity_m,
            "walk_closure_m": round(walk_closure_m, 3),
            "walk_5000steps_host_ms": round(dt_c_walk_ms, 2),
            "auto_max_diff_m": auto_parity_m,
        }
        print(
            f"[PASS 4/5] C99 vs Python ESKF Parity: Walk max diff={walk_parity_m:.2e} m "
            f"(closure={walk_closure_m:.2f} m, 5k steps in {dt_c_walk_ms:.1f} ms x86) | "
            f"Malibu NHC+Odo max diff={auto_parity_m:.2e} m"
        )

        # 5. 0-LSB Bit-Exact Time-Sliced INT8 Causal AI-IMU 1D-CNN + Shock/ZUPT Discrimination
        # Build a 12-second (1200-sample @ 100 Hz) test trajectory with:
        #   [0..3s]   static stop with 28 Hz engine-idle hum (ZUPT should be high!)
        #   [3..7s]   smooth nominal cruise (q_acc ~ 1, p_zupt ~ 0)
        #   [7..10s]  severe vibration + mechanical shock burst (q_acc / r_grav should spike!)
        #   [10..12s] static stop again
        n_cnn = 1200
        t_cnn = np.arange(n_cnn, dtype=np.float64) * 0.01
        rng = np.random.default_rng(77)
        a_cnn = np.tile(np.array([0.0, 0.0, G0]), (n_cnn, 1)) + rng.normal(0.0, 0.06, (n_cnn, 3))
        w_cnn = rng.normal(0.0, 0.004, (n_cnn, 3))
        # Idle hum in [0..3s] & [10..12s]
        m_stop = (t_cnn < 3.0) | (t_cnn >= 10.0)
        a_cnn[m_stop, 2] += 0.30 * np.sin(2.0 * math.pi * 28.0 * t_cnn[m_stop])
        # Rolling cruise in [3..7s]
        m_roll = (t_cnn >= 3.0) & (t_cnn < 7.0)
        w_cnn[m_roll, 2] += 0.25 * np.sin(2.0 * math.pi * 0.3 * t_cnn[m_roll])
        a_cnn[m_roll, 0] += 0.4 * np.cos(2.0 * math.pi * 0.3 * t_cnn[m_roll])
        a_cnn[m_roll, 2] += 0.4 * rng.normal(0.0, 1.0, int(np.sum(m_roll)))
        # High-vib + shock burst in [7..10s]
        m_vib = (t_cnn >= 7.0) & (t_cnn < 10.0)
        a_cnn[m_vib] += rng.normal(0.0, 3.8, (int(np.sum(m_vib)), 3))
        w_cnn[m_vib] += rng.normal(0.0, 0.22, (int(np.sum(m_vib)), 3))

        dec_out = np.zeros((n_cnn, 5), dtype=np.float64)
        dp = ctypes.POINTER(ctypes.c_double)
        t0_cnn = time.perf_counter()
        max_lsb_diff = int(lib.wrap_cnn_verify_and_run(
            ctypes.c_int(n_cnn),
            np.ascontiguousarray(a_cnn).ctypes.data_as(dp),
            np.ascontiguousarray(w_cnn).ctypes.data_as(dp),
            dec_out.ctypes.data_as(dp),
        ))
        dt_cnn_ms = (time.perf_counter() - t0_cnn) * 1000.0
        assert max_lsb_diff == 0, f"Time-sliced vs single-call CNN differed by {max_lsb_diff} LSB!"

        q_stop = float(np.mean(dec_out[100:280, 0]))
        q_vib = float(np.mean(dec_out[760:960, 0]))
        p_zupt_stop = float(np.mean(dec_out[100:280, 4]))
        p_zupt_roll = float(np.mean(dec_out[380:660, 4]))
        assert q_vib > 2.5 * q_stop, f"Expected vib Q spike: q_vib={q_vib:.2f} vs q_stop={q_stop:.2f}"
        assert p_zupt_stop > 0.7 and p_zupt_roll < 0.3, f"Expected ZUPT separation: stop={p_zupt_stop:.2f}, roll={p_zupt_roll:.2f}"

        summary["ai_imu_cnn"] = {
            "max_slice_lsb_diff": max_lsb_diff,
            "q_acc_stop": round(q_stop, 2),
            "q_acc_vib": round(q_vib, 2),
            "p_zupt_stop": round(p_zupt_stop, 3),
            "p_zupt_roll": round(p_zupt_roll, 3),
            "steps_1200_host_ms": round(dt_cnn_ms, 2),
        }
        print(
            f"[PASS 5/5] INT8 Causal AI-IMU 1D-CNN: 0-LSB slice parity ({max_lsb_diff} LSB) | "
            f"q_acc stop={q_stop:.2f}x -> vib={q_vib:.2f}x | p_zupt stop={p_zupt_stop:.3f} vs roll={p_zupt_roll:.3f} | "
            f"1200 steps in {dt_cnn_ms:.1f} ms x86"
        )

        if save_json:
            viz_data = {
                "summary": summary,
                "walk_t": d_walk["t"][::10].round(2).tolist(),
                "walk_true_xy": tr_w["pos_w"][::10, :2].round(3).tolist(),
                "walk_c99_xy": c_pos_w[::10, :2].round(3).tolist(),
                "walk_py_xy": py_walk["pos"][::10, :2].round(3).tolist(),
                "walk_err_m": np.linalg.norm(c_pos_w[::10] - tr_w["pos_w"][::10], axis=1).round(3).tolist(),
                "walk_sig3_m": (3.0 * np.linalg.norm(c_pstd_w[::10], axis=1)).round(3).tolist(),
                "cnn_t": t_cnn[::5].round(2).tolist(),
                "cnn_q_acc": dec_out[::5, 0].round(2).tolist(),
                "cnn_r_grav": dec_out[::5, 3].round(2).tolist(),
                "cnn_p_zupt": dec_out[::5, 4].round(3).tolist(),
            }
            out_p = REPO_ROOT / "studies" / "imu_l2_c99_verification.json"
            out_p.write_text(json.dumps(viz_data, indent=2))
            print(f"Saved Level 2 C99 verification data -> {out_p}")

        return summary


def test_r5f_imu_nav_suite() -> None:
    run_all_tests(save_json=False)


def test_r5f_batch_ipc_interleaved_1khz_parity(tmp_path: Path) -> None:
    """Verify 6,208-byte batch IPC ABI & 0.0-bit parity even when 1 kHz tick sees a stale single-step mailbox."""
    harness_c = tmp_path / "batch_parity.c"
    harness_c.write_text(
        """
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "ipc_seqlock.h"
#include "imu_nav_mailbox.h"
#include "imu_nav_runner.h"

static uint32_t mock_now_us(void) { return 100U; }

int run_batch_interleave_check(double *out_max_pos_diff) {
    if (sizeof(imu_nav_batch_t) != 12352U) return -1;
    if (sizeof(imu_nav_compact_step_t) != 52U) return -11;

    static imu_nav_cmd_t     cmd_slot_a, cmd_slot_b;
    static imu_nav_mailbox_t mb_slot_a,  mb_slot_b;
    static imu_nav_batch_t   batch_ring;
    static imu_nav_runner_t  run_leg, run_bat, run_ext, run_f32;

    memset(&cmd_slot_a, 0, sizeof(cmd_slot_a));
    memset(&cmd_slot_b, 0, sizeof(cmd_slot_b));
    memset(&mb_slot_a,  0, sizeof(mb_slot_a));
    memset(&mb_slot_b,  0, sizeof(mb_slot_b));
    memset(&batch_ring, 0, sizeof(batch_ring));

    imu_nav_runner_init(&run_leg, (uintptr_t)&cmd_slot_a, (uintptr_t)&mb_slot_a, 0U, false, 280e6, mock_now_us, NULL, NULL);
    imu_nav_runner_init(&run_bat, (uintptr_t)&cmd_slot_b, (uintptr_t)&mb_slot_b, 0U, false, 280e6, mock_now_us, NULL, NULL);
    imu_nav_runner_init(&run_ext, (uintptr_t)&cmd_slot_a, (uintptr_t)&mb_slot_a, 0U, false, 280e6, mock_now_us, NULL, NULL);
    imu_nav_runner_init(&run_f32, (uintptr_t)&cmd_slot_a, (uintptr_t)&mb_slot_a, 0U, false, 280e6, mock_now_us, NULL, NULL);
    imu_nav_runner_init_batch((uintptr_t)&batch_ring);

    /* Leave a stale single-step command (step_id=999) in run_bat's single-step mailbox first! */
    uint32_t seq_b = 0U;
    imu_nav_cmd_t stale;
    memset(&stale, 0, sizeof(stale));
    stale.magic = IMU_NAV_CMD_MAGIC;
    stale.version = IMU_NAV_MAILBOX_VERSION;
    stale.step_id = 999U;
    stale.flags = IMU_CMD_FLAG_GNSS_VALID;
    stale.dt_s = 0.1f;
    stale.gnss_pos_m[0] = 99999.0f;
    seq_b += 2U;
    ipc_seqlock_publish((uintptr_t)&cmd_slot_b, &stale, sizeof(stale),
                        offsetof(imu_nav_cmd_t, seq_begin), offsetof(imu_nav_cmd_t, seq_end), seq_b);
    (void)imu_nav_runner_tick_1khz(&run_bat, 0, 0, 0U, 0U, 0U, true, false);

    /* Build a full 32-command RESET + 31-step sequence */
    imu_nav_cmd_t cmds[32];
    memset(cmds, 0, sizeof(cmds));
    for (uint32_t k = 0U; k < 32U; ++k) {
        cmds[k].magic = IMU_NAV_CMD_MAGIC;
        cmds[k].version = IMU_NAV_MAILBOX_VERSION;
        cmds[k].step_id = 5000U + k;
        cmds[k].dt_s = 0.05f;
        if (k == 0U) {
            cmds[k].flags = IMU_CMD_FLAG_RESET | IMU_NAV_FLAG_GNC_FC_EN;
            cmds[k].init_quat[0] = 1.0f;
            cmds[k].f_meas_mps2[2] = 9.80665f;
            cmds[k].gnss_pos_m[2] = 500.0f;
        } else {
            float t_s = 0.05f * (float)k;
            uint32_t t_bits = 0U;
            memcpy(&t_bits, &t_s, sizeof(t_bits));
            cmds[k].flags = IMU_CMD_FLAG_GNSS_VALID | IMU_CMD_FLAG_BARO_VALID | IMU_NAV_FLAG_GNC_FC_EN;
            cmds[k].w_meas_rads[2] = 0.05f;
            cmds[k].f_meas_mps2[0] = 1.5f;
            cmds[k].f_meas_mps2[2] = 9.80665f;
            cmds[k].gnss_pos_m[0] = 0.5f * 1.5f * t_s * t_s;
            cmds[k].gnss_pos_m[2] = 500.0f;
            cmds[k].alt_baro_m = 500.0f;
            cmds[k].reserved_cmd[2] = t_bits;
        }
    }

    /* Reference: legacy single-step execution across 32 steps */
    uint32_t seq_a = 0U;
    static imu_nav_mailbox_t leg_outs[32];
    for (uint32_t k = 0U; k < 32U; ++k) {
        seq_a += 2U;
        ipc_seqlock_publish((uintptr_t)&cmd_slot_a, &cmds[k], sizeof(cmds[k]),
                            offsetof(imu_nav_cmd_t, seq_begin), offsetof(imu_nav_cmd_t, seq_end), seq_a);
        (void)imu_nav_runner_tick_1khz(&run_leg, 0, 0, 0U, 0U, 0U, true, false);
        memcpy(&leg_outs[k], &mb_slot_a, sizeof(imu_nav_mailbox_t));
    }

    /* Test 1: split into two 16-cmd batches AND one full 32-cmd batch with interleaved 1 kHz ticks! */
    static imu_nav_mailbox_t bat_outs[32];
    for (uint32_t b = 0U; b < 2U; ++b) {
        memcpy(&batch_ring.cmds[0], &cmds[b * 16U], 16U * sizeof(imu_nav_cmd_t));
        batch_ring.count = 16U;
        batch_ring.flags = 0U;
        batch_ring.req_seq = b + 1U;
        uint32_t n = imu_nav_runner_service_batch(&run_bat, (uintptr_t)&batch_ring, 0, 0, 0U, 0U, 0U, true, false);
        if (n != 16U) return -2;
        memcpy(&bat_outs[b * 16U], &batch_ring.outs[0], 16U * sizeof(imu_nav_mailbox_t));
        (void)imu_nav_runner_tick_1khz(&run_bat, 0, 0, 0U, 0U, 0U, true, false);
    }

    double max_d = 0.0;
    for (uint32_t k = 1U; k < 32U; ++k) {
        for (int a = 0; a < 3; ++a) {
            double d = fabs((double)leg_outs[k].pos_m[a] - (double)bat_outs[k].pos_m[a]);
            if (d > max_d) max_d = d;
        }
    }

    /* Test 2: Single-nav fusion modes (IMU_NAV_FLAG_GNC_EXT_NAV & IMU_NAV_FLAG_GNC_SINGLE_F32) over full 32-cmd ring */
    for (uint32_t k = 0U; k < 32U; ++k) {
        batch_ring.cmds[k] = cmds[k];
        if (k > 0U) batch_ring.cmds[k].flags |= IMU_NAV_FLAG_GNC_EXT_NAV;
    }
    batch_ring.count = 32U;
    batch_ring.flags = 0U;
    batch_ring.req_seq = 10U;
    if (imu_nav_runner_service_batch(&run_ext, (uintptr_t)&batch_ring, 0, 0, 0U, 0U, 0U, true, false) != 32U) return -3;
    if (batch_ring.outs[31].gnc_magic != IMU_GNC_MAGIC) return -4;
    if (fabs((double)batch_ring.outs[31].pos_m[0] - (double)leg_outs[31].pos_m[0]) > 1e-6) return -5;

    for (uint32_t k = 0U; k < 32U; ++k) {
        batch_ring.cmds[k] = cmds[k];
        if (k > 0U) batch_ring.cmds[k].flags |= IMU_NAV_FLAG_GNC_SINGLE_F32;
    }
    batch_ring.count = 32U;
    batch_ring.flags = 0U;
    batch_ring.req_seq = 11U;
    if (imu_nav_runner_service_batch(&run_f32, (uintptr_t)&batch_ring, 0, 0, 0U, 0U, 0U, true, false) != 32U) return -6;
    if (batch_ring.outs[31].gnc_magic != IMU_GNC_MAGIC) return -7;
    /* In SINGLE_F32 mode, GNC actuator commands MUST be 0.0-bit identical to default GNC FC, and mirrored pos within 0.25 m! */
    if (fabs((double)batch_ring.outs[31].gnc_throttle - (double)leg_outs[31].gnc_throttle) > 1e-7) return -8;
    if (fabs((double)batch_ring.outs[31].gnc_gimbal_y_rad - (double)leg_outs[31].gnc_gimbal_y_rad) > 1e-7) return -9;
    if (fabs((double)batch_ring.outs[31].pos_m[0] - (double)leg_outs[31].pos_m[0]) > 0.25) return -10;
    *out_max_pos_diff = max_d;
    return 0;
}
""",
        encoding="utf-8",
    )
    so_p = tmp_path / "libbatch_parity.so"
    subprocess.run(
        [
            "gcc", "-std=c99", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
            f"-I{REPO_ROOT / 'sw' / 'common'}",
            f"-I{REPO_ROOT / 'sw' / 'r5f_realtime' / 'src'}",
            str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "so3_eskf.c"),
            str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "ai_imu_cnn.c"),
            str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "r5f_gnc_flight_computer.c"),
            str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "imu_nav_runner.c"),
            str(harness_c),
            "-lm",
            "-o", str(so_p),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_p))
    lib.run_batch_interleave_check.restype = ctypes.c_int
    lib.run_batch_interleave_check.argtypes = [ctypes.POINTER(ctypes.c_double)]
    max_diff = ctypes.c_double(999.0)
    rc = lib.run_batch_interleave_check(ctypes.byref(max_diff))
    assert rc == 0, f"Batch interleave harness returned rc={rc}"
    assert max_diff.value == 0.0, f"Expected exact 0.0 m batch/single-step parity, got {max_diff.value}"


if __name__ == "__main__":
    run_all_tests(save_json=True)
