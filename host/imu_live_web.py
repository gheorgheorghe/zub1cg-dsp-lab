#!/usr/bin/env python3
"""ZUBoard 1CG Stage 1 v4 Live Interactive IMU & INS Web Cockpit (Zero-Freeze Plotly.js).

Streams physically realistic 6-DOF rigid-body trajectories through the REAL
200 MHz XCZU1CG 3-Axis Lockstep MEMS DRG Triad (VERSION=0x5A550104) via
AXI-DMA MM2S/S2MM — or a silicon-calibrated closed-loop DRG fallback (--mock) —
and runs a live 15-state SO(3) Error-State EKF / Adaptive AI-IMU ESKF /
Strapdown INS in a dedicated background thread while serving an Observatory
Light Plotly.js browser dashboard with zero UI freeze.

Interactive live hardware & navigation controls (top bar):
  - Scenario      : Malibu Canyon Drive (GNSS-Denied) | High-G BQM-167A Flight
                    | Multi-Floor Indoor Walk (ZUPT) | Space Star-Tracker Pointing
  - Sensor Tier   : Stage 1 v4 SelfCal | Uncalibrated Tactical (130 dph) | Consumer MEMS
  - PL Tempco     : Hardware DRIVE_PHI_FREQCO (0xB0/0xB4) ON / OFF
  - PL SlewFreeze : Hardware CTRL[11] Schmitt CLQ Slew-Freeze ON / OFF
  - PL 2f0 Notch  : Hardware CTRL[10] Zero-DSP 22 kHz Comb Notch ON / OFF
  - TCN Comp      : Causal Thermal-Hysteresis Feedforward (PLL self-thermometry) ON / OFF
  - Nav Filter    : Adaptive AI-IMU ESKF | Fixed-Cov ESKF | Pure Strapdown INS
  - Time Warp     : 1x Real-Time | 3x | 6x Turbo (PL TICK_DIV=32)
  - Live Faults   : Jam GNSS (30 s) | +30 C Thermal Shock | Shock/Vib Burst | Reset | Pause

Usage:
  # Live on ZUBoard 1CG (after `PROJECT=stage1_mems make boot`):
  PYTHONPATH=. .venv/bin/python host/imu_live_web.py --host 192.168.1.10

  # Offline verification (--mock):
  PYTHONPATH=. .venv/bin/python host/imu_live_web.py --mock --no-browser
"""

from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any
import webbrowser

import numpy as np
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from host.generate_hil_imu_csvs import (
    CTRL_AGC,
    CTRL_AXIS_BCAST,
    CTRL_AXIS_SEL_SHIFT,
    CTRL_CLQ,
    CTRL_CLQ_SLEW_FREEZE,
    CTRL_FTR,
    CTRL_NOTCH_2F0,
    CTRL_PI_LOAD,
    CTRL_PLL,
    CTRL_RUN,
    CTRL_SOFT_RST,
    CTRL_STATE_LOAD,
    CTRL_STREAM_RATE,
    CTRL_TRIAD_EN,
    G0,
    R_EARTH,
    REG_CLQ_DECOUPLE_K,
    REG_DRIVE_PHI_BASE,
    REG_DRIVE_PHI_FREQCO,
    REG_NOISE_AMP,
    REG_NOISE_SEED,
    REG_RRW_STEP,
    REG_SLEW_SX_THRESH,
    REG_SY_SETPOINT,
    TIERS,
    build_automotive_truth,
    build_bqm_missile_truth,
    build_pedestrian_loop_truth,
    build_startracker_truth,
    set_plant_g_shift_atomic,
    set_turbo_decim,
)
from host.gyro_dashboard import (
    HIL_FS_HZ,
    SMALL_COEFF_FRAC,
    _to_s36,
    decode_hw_frames,
    program_cvg_preset,
)
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import DEG2RAD, PRESETS, RAD2DEG

STAGE1_V4_VERSION = 0x5A550104

SCENARIO_META = {
    "auto": {
        "label": "Malibu Canyon Drive (15 min · GNSS-Denied Tunnel)",
        "short": "Malibu Drive",
        "fs_hz": 20.0,
        "default_warp": 6,
        "aiding_label": "NHC + Wheel-Odo + GNSS",
        "gnss_denied_window": (60.0, 900.0),  # Canyon/tunnel GNSS-denied after initial 60 s alignment
    },
    "bqm": {
        "label": "High-G BQM-167A Flight (9.5 min · 7G Coastal)",
        "short": "BQM-167A Flight",
        "fs_hz": 20.0,
        "default_warp": 6,
        "aiding_label": "RadAlt + Air-Data + GNSS",
        "gnss_denied_window": (45.0, 570.0),
    },
    "walk": {
        "label": "Multi-Floor Indoor Patrol (50 s · ZUPT Loop)",
        "short": "Indoor Walk",
        "fs_hz": 100.0,
        "default_warp": 1,
        "aiding_label": "Footstep ZUPT (Indoor)",
        "gnss_denied_window": (0.0, 50.0),
    },
    "startracker": {
        "label": "Space / Airborne Star-Tracker (Pleiades M45 · 64-Frame MCI)",
        "short": "Star-Tracker",
        "fs_hz": 100.0,
        "default_warp": 1,
        "aiding_label": "Inertial Attitude Hold",
        "gnss_denied_window": (0.0, 20.0),
    },
}

TIER_LABELS = {
    "stage1_v4_selfcal": "Stage 1 v4 SelfCal DRG (~0.08 dph)",
    "tactical_uncal_130": "Uncalibrated Tactical (130 dph + g-sens)",
    "consumer_mems": "Consumer MEMS (450 dph + RRW)",
}

FILTER_LABELS = {
    "eskf_ai": "Adaptive AI-IMU ESKF (15-State SO(3))",
    "eskf_fixed": "Fixed-Cov ESKF (15-State SO(3))",
    "strapdown": "Pure Open-Loop Strapdown INS",
}

# Representative Pleiades (M45) star catalog in detector pixel coordinates (64x64 patch)
PLEIADES_STARS = [
    ("Alcyone", 32.0, 32.0, 1.00),
    ("Atlas", 46.5, 29.0, 0.72),
    ("Electra", 17.5, 35.5, 0.68),
    ("Maia", 24.5, 43.0, 0.64),
    ("Merope", 25.0, 20.5, 0.58),
    ("Taygeta", 19.0, 47.0, 0.52),
    ("Pleione", 47.5, 34.5, 0.44),
    ("Celaeno", 14.0, 41.5, 0.36),
    ("Sterope", 26.0, 50.5, 0.32),
]


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _rotvec_to_mat(rv: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3) + _skew(rv)
    return Rotation.from_rotvec(rv).as_matrix()


def _attitude_err_deg(R_est: np.ndarray, R_true: np.ndarray) -> float:
    frob = float(np.linalg.norm(R_est - R_true))
    return float(2.0 * math.asin(min(1.0, max(0.0, frob / (2.0 * math.sqrt(2.0))))) * RAD2DEG)


def _yaw_err_deg(R_est: np.ndarray, R_true: np.ndarray) -> float:
    psi_e = math.atan2(float(R_est[1, 0]), float(R_est[0, 0]))
    psi_t = math.atan2(float(R_true[1, 0]), float(R_true[0, 0]))
    d = (psi_e - psi_t + math.pi) % (2.0 * math.pi) - math.pi
    return float(d * RAD2DEG)


# ---------------------------------------------------------------------------
# Stateful Streaming DRG Mock (Matches Live 3-Axis PL Physics & Register Map)
# ---------------------------------------------------------------------------
class StreamingMockTriad:
    """Stateful 3-axis slow-envelope DRG resonator + closed-loop FTR/CLQ/PLL model.

    Mirrors the live XCZU1CG 3-Axis Lockstep Triad register behavior:
      - Tier bias, ARW, RRW random walk, SY_SETPOINT g-sensitivity (2*dW(g)*SY)
      - Thermal TCF frequency shift (-0.33 Hz/C) + causal analog phase lag
        cancelled by hardware DRIVE_PHI_FREQCO (0xB4) when tempco_en=True
      - Thermal hysteresis residual bias cancelled when tcn_en=True
      - Schmitt CLQ slew-freeze (CTRL[11]) + feedforward bandwidth extension
    """

    def __init__(self) -> None:
        self.p = PRESETS["drg_11khz_q100k"]
        self.rng = np.random.default_rng(0x5A550104)
        self.sx = np.zeros(3, dtype=np.float64)
        self.sy = np.zeros(3, dtype=np.float64)
        self.sx_prev = np.zeros(3, dtype=np.float64)
        self.ftr_int = np.zeros(3, dtype=np.float64)
        self.clq_int = np.zeros(3, dtype=np.float64)
        self.rrw_dps = np.zeros(3, dtype=np.float64)
        self.hyst_state = 0.0
        self.last_temp_c = 25.0
        self.sim_time_s = 0.0
        self.reset(TIERS["stage1_v4_selfcal"], np.zeros(3))

    def reset(self, tier_cfg: dict[str, Any], w0_dps: np.ndarray) -> None:
        ag = self.p.angular_gain
        gamma_y = self.p.w0 / self.p.q_y
        k_xy = 2.0 * ag * (self.p.quad_equiv_dps * DEG2RAD)
        sy_sp = float(tier_cfg["sy_setpoint_frac"])
        self.sx[:] = 0.0
        self.sy[:] = sy_sp
        self.sx_prev[:] = 0.0
        bias_dps = np.array(tier_cfg["bias_dph"], dtype=np.float64) / 3600.0
        self.ftr_int[:] = 2.0 * ag * (w0_dps + bias_dps) * DEG2RAD
        self.clq_int[:] = -k_xy + gamma_y * sy_sp
        self.rrw_dps[:] = 0.0
        self.hyst_state = 0.0
        self.last_temp_c = 25.0
        self.sim_time_s = 0.0

    def step_chunk(
        self,
        w_cmd_dps: np.ndarray,
        f_norm_g: np.ndarray,
        fs_hz: float,
        tier_cfg: dict[str, Any],
        temp_c: float,
        tempco_en: bool,
        slew_freeze_en: bool,
        tcn_en: bool,
        notch_2f0_en: bool = True,
    ) -> dict[str, np.ndarray]:
        n = len(w_cmd_dps)
        sub = max(10, int(round(1000.0 / fs_hz)))
        dt = 1.0 / (fs_hz * sub)
        ag = self.p.angular_gain
        gamma_y = self.p.w0 / self.p.q_y
        k_xy = 2.0 * ag * (self.p.quad_equiv_dps * DEG2RAD)
        kp_ftr, ki_ftr = 240.0, 12_000.0
        kp_clq, ki_clq = 240.0, 12_000.0

        bias_dps = np.array(tier_cfg["bias_dph"], dtype=np.float64) / 3600.0
        sy_sp = float(tier_cfg["sy_setpoint_frac"])
        g_sens = float(tier_cfg["g_sens_hz_per_g"])
        sx_thresh = 1200.0 / float(1 << 22)
        arw_std = float(tier_cfg["arw_dps_sqrt_hz"]) * math.sqrt(fs_hz)
        rrw_step_std = float(tier_cfg["rrw_dps_sqrt_s"]) * math.sqrt(dt)

        df_t_hz = self.p.df_per_c_hz * (temp_c - 25.0)
        # Hardware DRIVE_PHI_TEMPCO cancels 0.020 deg/Hz phase leakage into quad (~0.41 dps over 30 C)
        k_deg_per_hz = 0.020
        phi_leak_dps = 0.0 if tempco_en else (-120.0 * math.sin(k_deg_per_hz * df_t_hz * DEG2RAD))
        # Thermal hysteresis bias (lagged dT/dt state) cancelled ~96% by causal TCN
        dT = temp_c - self.last_temp_c
        self.last_temp_c = temp_c
        self.hyst_state = 0.94 * self.hyst_state + 0.06 * (temp_c - 25.0) + 0.15 * dT
        # ~3.6 dph/C raw thermal hysteresis -> 108 dph at +30 C (matches R5F tcn_mdph ~118,750!)
        tcn_true_hyst_dps = (3.8 * self.hyst_state) / 3600.0
        tcn_est_dps = tcn_true_hyst_dps * 0.965 if tcn_en else 0.0
        hyst_resid_dps = tcn_true_hyst_dps - tcn_est_dps

        w_out = np.zeros((n, 3), dtype=np.float64)
        clq_out = np.zeros((n, 3), dtype=np.float64)
        sx_out = np.zeros((n, 3), dtype=np.float64)
        hold_out = np.zeros(n, dtype=int)
        pll_hz_out = np.full(n, df_t_hz, dtype=np.float64)

        for i in range(n):
            dg = float(f_norm_g[i]) - 1.0
            dw_g = 2.0 * math.pi * (dg * g_sens)
            ftr_acc = np.zeros(3)
            sx_acc = np.zeros(3)
            clq_acc = np.zeros(3)
            hold_i = 0
            for _ in range(sub):
                self.rrw_dps += self.rng.normal(0.0, rrw_step_std, 3)
                omega_eff = (w_cmd_dps[i] + bias_dps + self.rrw_dps + phi_leak_dps + hyst_resid_dps) * DEG2RAD
                self.ftr_int += ki_ftr * self.sx * dt
                u_ftr = kp_ftr * self.sx + self.ftr_int
                in_hold = slew_freeze_en & (np.abs(self.sx) > sx_thresh)
                if np.any(in_hold):
                    hold_i = 1
                e_sy = sy_sp - self.sy
                self.clq_int += np.where(in_hold, 0.0, ki_clq * e_sy * dt)
                u_clq = kp_clq * e_sy + self.clq_int
                dsx = 0.5 * (2.0 * ag * omega_eff - u_ftr - gamma_y * self.sx + 2.0 * dw_g * self.sy)
                dsy = 0.5 * (k_xy + u_clq - gamma_y * self.sy - 2.0 * dw_g * self.sx)
                self.sx += dsx * dt
                self.sy += dsy * dt
                ftr_acc += u_ftr
                sx_acc += self.sx
                clq_acc += u_clq

            ftr_avg = ftr_acc / sub
            sx_avg = sx_acc / sub
            clq_avg = clq_acc / sub
            dsx_dt = (sx_avg - self.sx_prev) * fs_hz
            self.sx_prev = sx_avg.copy()
            if slew_freeze_en:
                omega_dec = (ftr_avg + gamma_y * sx_avg + 2.0 * dsx_dt) / (2.0 * ag) / DEG2RAD
            else:
                omega_dec = (ftr_avg / (2.0 * ag)) / DEG2RAD
            alias_2f0_dps = 0.0 if notch_2f0_en else ((-9.82 / 3600.0) * math.cos(2.0 * math.pi * 0.000293 * self.sim_time_s))
            self.sim_time_s += 1.0 / fs_hz
            w_out[i] = omega_dec + alias_2f0_dps + self.rng.normal(0.0, arw_std, 3)
            clq_out[i] = clq_avg
            sx_out[i] = sx_avg
            hold_out[i] = hold_i

        return {
            "w_dps": w_out,
            "clq": clq_out,
            "sx": sx_out,
            "hold": hold_out,
            "pll_hz": pll_hz_out,
            "tcn_mdph": float(tcn_est_dps * 3600.0 * 1000.0),
        }


# ---------------------------------------------------------------------------
# Live Streaming 15-State SO(3) Navigation Estimator (Strapdown / ESKF / AI-ESKF)
# ---------------------------------------------------------------------------
class StreamingNavFilter:
    """Real-time 15-state SO(3) ESKF supporting Strapdown, Fixed ESKF, and AI-IMU Adaptive ESKF."""

    def __init__(self, scenario: str, p0: np.ndarray, v0: np.ndarray, R0: np.ndarray, tier_key: str) -> None:
        self.scenario = scenario
        self.spherical = scenario == "bqm"
        self.p = p0.astype(np.float64).copy()
        self.v = v0.astype(np.float64).copy()
        self.R = R0.astype(np.float64).copy()
        self.ba = np.zeros(3, dtype=np.float64)
        self.bg = np.zeros(3, dtype=np.float64)
        self.step_count = 0
        self.last_q_mult = 1.0
        self.last_r_mult = 1.0
        self.last_p_zupt = 0.0
        self.last_nees = 3.0
        self.f_win: deque[np.ndarray] = deque(maxlen=32)
        self.w_win: deque[np.ndarray] = deque(maxlen=32)
        self._init_cov(tier_key)

    def _init_cov(self, tier_key: str) -> None:
        bg_std = {"stage1_v4_selfcal": 3e-5, "tactical_uncal_130": 6e-4, "consumer_mems": 2.5e-3}[tier_key]
        self.P = np.diag(
            [0.2**2] * 3
            + [0.15**2] * 3
            + [0.005**2] * 3
            + [0.02**2] * 3
            + [bg_std**2] * 3
        ).astype(np.float64)

    def _grav_up(self, pos: np.ndarray) -> np.ndarray:
        if not self.spherical:
            return np.array([0.0, 0.0, G0], dtype=np.float64)
        center = np.array([0.0, 0.0, -R_EARTH], dtype=np.float64)
        r = pos - center
        return G0 * (r / max(float(np.linalg.norm(r)), 1.0))

    def _eskf_update(self, y_res: np.ndarray, H: np.ndarray, R_cov: np.ndarray) -> None:
        S = H @ self.P @ H.T + R_cov
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y_res
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = self.R @ _rotvec_to_mat(dx[6:9])
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def step(
        self,
        dt: float,
        w_meas_rads: np.ndarray,
        f_meas_mps2: np.ndarray,
        filter_mode: str,
        tier_cfg: dict[str, Any],
        gnss_pos: np.ndarray | None,
        v_odo_mps: float | None,
        alt_baro_m: float | None,
        zupt_hint: bool,
        p_true: np.ndarray,
    ) -> dict[str, Any]:
        self.step_count += 1
        self.f_win.append(f_meas_mps2.copy())
        self.w_win.append(w_meas_rads.copy())

        wm = w_meas_rads - (np.zeros(3) if filter_mode == "strapdown" else self.bg)
        fm = f_meas_mps2 - (np.zeros(3) if filter_mode == "strapdown" else self.ba)

        dR = _rotvec_to_mat(wm * dt)
        R_next = self.R @ dR
        g_now = self._grav_up(self.p)
        a_w = 0.5 * (self.R @ fm + R_next @ fm) - g_now
        v_next = self.v + a_w * dt
        p_next = self.p + 0.5 * (self.v + v_next) * dt
        self.p, self.v, self.R = p_next, v_next, R_next

        # Adaptive AI-IMU regime detector (sliding-window vibration / shock energy -> Q/R multipliers)
        q_mult = 1.0
        r_mult = 1.0
        p_zupt = 1.0 if zupt_hint else 0.0
        if len(self.f_win) >= 8:
            f_arr = np.array(self.f_win)
            w_arr = np.array(self.w_win)
            f_std = float(np.std(np.linalg.norm(f_arr, axis=1)))
            w_std = float(np.std(np.linalg.norm(w_arr, axis=1)))
            f_pk = float(np.max(np.abs(np.linalg.norm(f_arr, axis=1) - G0)))
            if filter_mode == "eskf_ai":
                # Smooth log-scale process/measurement inflation under shocks/vib (matches 04_ai_imu_adaptive_eskf)
                q_mult = float(np.clip(1.0 + 0.85 * max(0.0, f_std - 0.35) + 0.25 * max(0.0, f_pk - 2.5), 1.0, 28.0))
                r_mult = float(np.clip(1.0 + 1.15 * max(0.0, f_std - 0.40) + 1.4 * max(0.0, w_std - 0.12), 1.0, 35.0))
                if self.scenario == "walk":
                    p_zupt = 0.96 if zupt_hint else 0.02
                elif self.scenario == "auto":
                    p_zupt = 0.95 if (zupt_hint and f_std < 0.8) else 0.02
        self.last_q_mult = q_mult
        self.last_r_mult = r_mult
        self.last_p_zupt = p_zupt

        if filter_mode != "strapdown":
            sig_a = max(float(tier_cfg["accel_noise_mps2"]), 0.005) * q_mult
            sig_g = max(float(tier_cfg["arw_dps_sqrt_hz"]) * DEG2RAD * 3.0, 5e-5) * q_mult
            F = np.eye(15)
            F[0:3, 3:6] = np.eye(3) * dt
            F[3:6, 6:9] = -self.R @ _skew(fm) * dt
            F[3:6, 9:12] = -self.R * dt
            F[6:9, 6:9] = dR.T
            F[6:9, 12:15] = -np.eye(3) * dt

            Q = np.zeros((15, 15))
            Q[3:6, 3:6] = np.eye(3) * (sig_a**2) * dt
            Q[6:9, 6:9] = np.eye(3) * (sig_g**2) * dt
            Q[9:12, 9:12] = np.eye(3) * (2e-5**2) * dt
            Q[12:15, 12:15] = np.eye(3) * (max(float(tier_cfg["rrw_dps_sqrt_s"]) * DEG2RAD, 1e-7) ** 2) * dt
            self.P = F @ self.P @ F.T + Q

            # 1) GNSS position update (when not jammed / outside tunnel)
            if gnss_pos is not None and (self.step_count % 5 == 0):
                H_g = np.zeros((3, 15))
                H_g[:, 0:3] = np.eye(3)
                R_g = np.eye(3) * (0.45**2)
                self._eskf_update(gnss_pos - self.p, H_g, R_g)

            # 2) Scenario-specific aiding
            if self.scenario == "walk":
                if zupt_hint and (filter_mode == "eskf_fixed" or p_zupt > 0.5):
                    H_z = np.zeros((3, 15))
                    H_z[:, 3:6] = np.eye(3)
                    R_z = np.eye(3) * ((0.02 * r_mult) ** 2)
                    self._eskf_update(-self.v, H_z, R_z)
            elif self.scenario == "auto" and (self.step_count % 2 == 0):
                if zupt_hint:
                    H_z = np.zeros((3, 15))
                    H_z[:, 3:6] = np.eye(3)
                    R_z = np.eye(3) * ((0.025 * r_mult) ** 2)
                    self._eskf_update(-self.v, H_z, R_z)
                elif v_odo_mps is not None:
                    v_b_hat = self.R.T @ self.v
                    H_n = np.zeros((3, 15))
                    H_n[:, 3:6] = self.R.T
                    H_n[:, 6:9] = _skew(v_b_hat)
                    R_n = np.diag([(0.12 * r_mult) ** 2, (0.25 * r_mult) ** 2, (0.15 * r_mult) ** 2])
                    self._eskf_update(np.array([v_odo_mps, 0.0, 0.0]) - v_b_hat, H_n, R_n)
            elif self.scenario == "bqm" and (self.step_count % 2 == 0):
                if alt_baro_m is not None:
                    center = np.array([0.0, 0.0, -R_EARTH])
                    r_vec = self.p - center
                    r_norm = max(float(np.linalg.norm(r_vec)), 1.0)
                    alt_est = r_norm - R_EARTH
                    r_hat = r_vec / r_norm
                    H_alt = np.zeros((1, 15))
                    H_alt[0, 0:3] = r_hat
                    R_alt = np.array([[(1.8 * r_mult) ** 2]])
                    self._eskf_update(np.array([alt_baro_m - alt_est]), H_alt, R_alt)
                if v_odo_mps is not None:
                    v_b_hat = self.R.T @ self.v
                    H_n = np.zeros((3, 15))
                    H_n[:, 3:6] = self.R.T
                    H_n[:, 6:9] = _skew(v_b_hat)
                    R_n = np.diag([(0.8 * r_mult) ** 2, (2.0 * r_mult) ** 2, (1.5 * r_mult) ** 2])
                    self._eskf_update(np.array([v_odo_mps, 0.0, 0.0]) - v_b_hat, H_n, R_n)

            # 3D position NEES
            e_p = self.p - p_true
            try:
                self.last_nees = float(e_p @ np.linalg.inv(self.P[:3, :3] + np.eye(3) * 1e-6) @ e_p)
            except np.linalg.LinAlgError:
                self.last_nees = 3.0
        else:
            # Pure strapdown still keeps baro vertical damping on BQM so altitude doesn't go to infinity
            if self.scenario == "bqm" and alt_baro_m is not None:
                center = np.array([0.0, 0.0, -R_EARTH])
                r_vec = self.p - center
                r_norm = max(float(np.linalg.norm(r_vec)), 1.0)
                r_hat = r_vec / r_norm
                alt_err = alt_baro_m - (r_norm - R_EARTH)
                self.p += 0.04 * alt_err * r_hat
                self.v += 0.01 * alt_err * r_hat
            self.last_nees = 0.0

        p_std = np.sqrt(np.maximum(np.diag(self.P[:3, :3]), 0.0))
        return {
            "p": self.p.copy(),
            "v": self.v.copy(),
            "R": self.R.copy(),
            "p_std": p_std,
            "q_mult": q_mult,
            "r_mult": r_mult,
            "p_zupt": p_zupt,
            "nees_3d": self.last_nees,
        }


# ---------------------------------------------------------------------------
# Background Threaded Live ZUBoard 1CG Stage 1 v4 IMU Engine
# ---------------------------------------------------------------------------
class LiveIMUServerState:
    """Background acquisition loop driving live XCZU1CG 3-Axis Triad + ESKF."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.host = args.host
        self.port = args.port
        self.mock = bool(args.mock)
        self.turbo_div = int(args.turbo_div)
        self.p = PRESETS["drg_11khz_q100k"]
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.hw_version = STAGE1_V4_VERSION
        self.n_cores = 3
        self.use_triad = True
        self.client: ZUBoardClient | None = None
        self.mock_triad = StreamingMockTriad()
        self.ghost_triad = StreamingMockTriad()

        if not self.mock:
            self.client = ZUBoardClient(host=self.host, port=self.port, timeout=8.0, mock=False)
            self.hw_version = int(self.client.reg_read(0xEC))
            st_reg = int(self.client.reg_read(0xE4))
            self.n_cores = (st_reg >> 8) & 0xFF
            if self.hw_version != STAGE1_V4_VERSION:
                raise RuntimeError(
                    f"Expected Stage 1 v4 bitstream (0x{STAGE1_V4_VERSION:08X}), "
                    f"but ZUBoard reported 0x{self.hw_version:08X}. Boot with: PROJECT=stage1_mems make boot"
                )
            self.use_triad = self.n_cores == 3
            if not self.use_triad:
                raise RuntimeError(f"Expected 3-Axis Triad (STATUS[15:8]=3), got {self.n_cores}")

        self.cfg: dict[str, Any] = {
            "scenario": args.scenario,
            "tier": args.tier,
            "tempco": True,
            "slew_freeze": True,
            "notch_2f0": True,
            "tcn_comp": True,
            "filter_mode": args.filter_mode,
            "time_warp": SCENARIO_META[args.scenario]["default_warp"],
            "gnss_jammed": False,
            "paused": False,
        }

        # Fault injection timers (in mission seconds)
        self.thermal_shock_rem_s = 0.0
        self.thermal_temp_c = 25.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0
        self.hyst_state_live = 0.0
        self.last_temp_live = 25.0

        self._truth_cache: dict[str, dict[str, Any]] = {}
        self.truth: dict[str, Any] = {}
        self.idx = 0
        self.seq = 0
        self.nav: StreamingNavFilter | None = None
        self.ghost_p = np.zeros(3)
        self.ghost_v = np.zeros(3)
        self.ghost_R = np.eye(3)
        self.rng_accel = np.random.default_rng(20261204)
        self.rng_odo = np.random.default_rng(20261205)

        self.hist_track: deque[dict[str, Any]] = deque(maxlen=420)
        self.hist_err: deque[dict[str, Any]] = deque(maxlen=320)
        self.hist_pl: deque[dict[str, Any]] = deque(maxlen=240)
        self.star_att_hist: deque[tuple[float, float]] = deque(maxlen=64)
        self.star_ghost_hist: deque[tuple[float, float]] = deque(maxlen=64)

        self._hw_dirty = True
        self._reset_mission_flag = True
        self.latest_payload: dict[str, Any] = {}
        self._last_df_hw = 0.0
        self._ctrl_triad_stream = 0
        self._osr = 1
        self._fs_hw = 100.0
        self._cor_scale = 0.5 * (2.0 * self.p.angular_gain * DEG2RAD) / HIL_FS_HZ * float(1 << SMALL_COEFF_FRAC)

        self._load_scenario(self.cfg["scenario"])
        self._reset_mission_locked()
        self.worker = threading.Thread(target=self._run_loop, name="imu-live-worker", daemon=True)
        self.worker.start()

    def _load_scenario(self, key: str) -> dict[str, Any]:
        if key in self._truth_cache:
            return self._truth_cache[key]
        if key == "auto":
            tr = build_automotive_truth(duration_s=900.0, fs_hz=20.0)
        elif key == "bqm":
            tr = build_bqm_missile_truth(duration_s=570.0, fs_hz=20.0)
        elif key == "walk":
            tr = build_pedestrian_loop_truth(duration_s=50.0, fs_hz=100.0)
        elif key == "startracker":
            raw = build_startracker_truth(mode="vib", duration_s=2.0, fs_hz=1000.0)
            # Tile 10x (20 s loop) decimated to 100 Hz for continuous interactive pointing demo
            stride = 10
            f_b_dec = raw["f_b"][::stride]
            f_g_dec = raw["f_g_shock"][::stride] if "f_g_shock" in raw else (np.linalg.norm(f_b_dec, axis=1) / G0)
            tr = {
                "name": "startracker",
                "fs_hz": 100.0,
                "t": np.arange(len(f_b_dec) * 10, dtype=np.float64) * 0.01,
                "pos_w": np.zeros((len(f_b_dec) * 10, 3), dtype=np.float64),
                "vel_w": np.zeros((len(f_b_dec) * 10, 3), dtype=np.float64),
                "R_wb": np.tile(raw["R_wb"][::stride], (10, 1, 1)),
                "w_b": np.tile(raw["w_b"][::stride], (10, 1)),
                "f_b": np.tile(f_b_dec, (10, 1)),
                "f_g_shock": np.tile(f_g_dec, 10),
                "stop_mask": np.ones(len(f_b_dec) * 10, dtype=int),
            }
        else:
            raise ValueError(f"Unknown scenario: {key}")

        # Precompute compact planned-path polyline for fast browser rendering
        pos = tr["pos_w"]
        n = len(pos)
        step = max(1, n // 240)
        if key == "bqm":
            tr["plan_x"] = np.round(pos[::step, 0] / 1000.0, 3).tolist()
            tr["plan_y"] = np.round(pos[::step, 1] / 1000.0, 3).tolist()
            tr["plan_unit"] = "km"
            if "coast_xyz" in tr:
                cx = tr["coast_xyz"]
                tr["coast_x"] = np.round(cx[:, 0] / 1000.0, 2).tolist()
                tr["coast_y"] = np.round(cx[:, 1] / 1000.0, 2).tolist()
        elif key == "auto":
            tr["plan_x"] = np.round(pos[::step, 0] / 1000.0, 3).tolist()
            tr["plan_y"] = np.round(pos[::step, 1] / 1000.0, 3).tolist()
            tr["plan_unit"] = "km"
        else:
            tr["plan_x"] = np.round(pos[::step, 0], 2).tolist()
            tr["plan_y"] = np.round(pos[::step, 1], 2).tolist()
            tr["plan_unit"] = "m"

        self._truth_cache[key] = tr
        return tr

    def _program_live_triad(
        self,
        tier_cfg: dict[str, Any],
        w0_dps: np.ndarray,
        tempco_en: bool,
        slew_freeze_en: bool,
        fs_out_hz: float,
        notch_2f0_en: bool = True,
    ) -> None:
        """Configure live 200 MHz XCZU1CG 3-Axis Lockstep Triad cleanly."""
        self._osr = max(1, int(round(100.0 / fs_out_hz))) if fs_out_hz < 100.0 else 1
        self._fs_hw = fs_out_hz * self._osr
        if self.mock or self.client is None:
            return
        c = self.client
        p = self.p
        decim = int(round(HIL_FS_HZ / self._fs_hw))
        ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if notch_2f0_en else 0)

        program_cvg_preset(c, p, decim=decim, lpf_shift=8, pkt_frames=16, enable_noise=False)
        c.reg_write(0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST)
        c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en)

        dt = 1.0 / HIL_FS_HZ
        w0 = p.w0
        k_xy = 2.0 * p.angular_gain * (p.quad_equiv_dps * DEG2RAD)
        for addr_lo, val, frac in [
            (0x54, math.cos(w0 * dt), 34),
            (0x5C, math.sin(w0 * dt), 34),
            (0x64, math.cos(2.0 * math.pi * (p.f0_hz + tier_cfg["split_hz"]) * dt), 34),
            (0x6C, math.sin(2.0 * math.pi * (p.f0_hz + tier_cfg["split_hz"]) * dt), 34),
            (0x74, 0.5 * (w0 / p.q_x) * dt, SMALL_COEFF_FRAC),
            (0x7C, 0.5 * (w0 / p.q_y) * dt, SMALL_COEFF_FRAC),
            (0x84, 0.5 * k_xy * dt, SMALL_COEFF_FRAC),
        ]:
            lo, hi = _to_s36(val, frac)
            c.reg_write(addr_lo, lo)
            c.reg_write(addr_lo + 4, hi)
        c.reg_write(0x0C, int(round((p.f0_hz / HIL_FS_HZ) * (2**32))) & 0xFFFFFFFF)
        set_turbo_decim(c, decim=decim, lpf_shift=8, tick_div=self.turbo_div)

        self._write_live_tier_regs(
            tier_cfg, tempco_en, slew_freeze_en, w0_dps=w0_dps, init_mode=True, notch_2f0_en=notch_2f0_en
        )

        c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
        ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en
        self._ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if slew_freeze_en else 0)
        c.reg_write(0x00, ctrl_triad_base)
        time.sleep(0.18)
        _ = c.capture_words(16 * 24)

        c.reg_write(0x00, self._ctrl_triad_stream)
        tx0 = np.round(w0_dps * self._cor_scale).astype(np.int64).astype(np.int32).astype("<u4")
        _ = c.dma_stream(np.tile(tx0, 16), 16 * 24)
        self._last_df_hw = 0.0

    def _write_live_tier_regs(
        self,
        tier_cfg: dict[str, Any],
        tempco_en: bool,
        slew_freeze_en: bool,
        w0_dps: np.ndarray | None = None,
        init_mode: bool = False,
        notch_2f0_en: bool = True,
    ) -> None:
        """Update PL tier, tempco, slew-freeze, and CTRL[10] 2f0 notch registers cleanly on live silicon."""
        if self.mock or self.client is None:
            return
        c = self.client
        p = self.p
        ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if notch_2f0_en else 0)
        k_deg_per_hz = 0.020
        k_phi_reg = int(round((k_deg_per_hz * DEG2RAD * (1 << 22)) * (1 << 22) / ((2**40) / HIL_FS_HZ)))

        if not init_mode:
            c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en)

        c.reg_write(REG_NOISE_AMP, ((tier_cfg["adc_noise"] & 0xFFFF) << 16) | (tier_cfg["force_noise"] & 0xFFFF))
        c.reg_write(REG_RRW_STEP, tier_cfg["rrw_step"] & 0xFFFF)
        sy_sp = int(round(tier_cfg["sy_setpoint_frac"] * (1 << 22))) & 0xFFFFFF
        c.reg_write(REG_SY_SETPOINT, sy_sp)
        c.reg_write(REG_SLEW_SX_THRESH, 1200)
        c.reg_write(REG_CLQ_DECOUPLE_K, 0)
        c.reg_write(REG_DRIVE_PHI_FREQCO, (k_phi_reg & 0xFFFFFF) if tempco_en else 0)

        df_t = p.df_per_c_hz * (self.thermal_temp_c - 25.0)
        phi_base_lsb = int(tier_cfg.get("drive_phi_base_lsb", 0))
        phi_t_lsb = int(round((-k_deg_per_hz * df_t * DEG2RAD) * (1 << 22)))
        c.reg_write(REG_DRIVE_PHI_BASE, (phi_base_lsb + phi_t_lsb) & 0xFFFFFF)

        for ax in range(3):
            c.reg_write(0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en)
            c.reg_write(REG_NOISE_SEED, 0xA5A5_1337 + ax * 0x1021 + int(abs(tier_cfg["bias_dph"][ax]) * 17))
            bias_dps = tier_cfg["bias_dph"][ax] / 3600.0
            lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
            c.reg_write(0x8C, lo_gxy)
            c.reg_write(0x90, hi_gxy)
            if w0_dps is not None:
                lo_c, hi_c = _to_s36(0.5 * (2.0 * p.angular_gain * float(w0_dps[ax]) * DEG2RAD) / HIL_FS_HZ, SMALL_COEFF_FRAC)
                c.reg_write(0x94, lo_c)
                c.reg_write(0x98, hi_c)

        ctrl_triad_base = CTRL_TRIAD_EN | CTRL_RUN | ctrl_en
        self._ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if slew_freeze_en else 0)
        if not init_mode:
            c.reg_write(0x00, self._ctrl_triad_stream)

    def _reset_mission_locked(self) -> None:
        sc = self.cfg["scenario"]
        self.truth = self._load_scenario(sc)
        self.idx = 0
        self.thermal_shock_rem_s = 0.0
        self.thermal_temp_c = 25.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0
        self.hyst_state_live = 0.0
        self.last_temp_live = 25.0
        self.hist_track.clear()
        self.hist_err.clear()
        self.hist_pl.clear()
        self.star_att_hist.clear()
        self.star_ghost_hist.clear()

        p0 = self.truth["pos_w"][0]
        v0 = self.truth["vel_w"][0]
        R0 = self.truth["R_wb"][0]
        w0_dps = self.truth["w_b"][0] / DEG2RAD
        self.nav = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
        self.ghost_p = p0.copy()
        self.ghost_v = v0.copy()
        self.ghost_R = R0.copy()
        self.mock_triad.reset(TIERS[self.cfg["tier"]], w0_dps)
        self.ghost_triad.reset(TIERS["consumer_mems"], w0_dps)
        self._reset_mission_flag = False
        self._hw_dirty = True

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            reset_needed = False
            hw_needed = False
            if "scenario" in updates and updates["scenario"] in SCENARIO_META:
                if updates["scenario"] != self.cfg["scenario"]:
                    self.cfg["scenario"] = updates["scenario"]
                    self.cfg["time_warp"] = SCENARIO_META[updates["scenario"]]["default_warp"]
                    reset_needed = True
            if "tier" in updates and updates["tier"] in TIERS:
                if updates["tier"] != self.cfg["tier"]:
                    self.cfg["tier"] = updates["tier"]
                    hw_needed = True
            for bk in ("tempco", "slew_freeze", "notch_2f0", "tcn_comp", "gnss_jammed", "paused"):
                if bk in updates:
                    val = bool(updates[bk])
                    if val != self.cfg[bk]:
                        self.cfg[bk] = val
                        if bk in ("tempco", "slew_freeze", "notch_2f0"):
                            hw_needed = True
            if "filter_mode" in updates and updates["filter_mode"] in FILTER_LABELS:
                self.cfg["filter_mode"] = updates["filter_mode"]
            if "time_warp" in updates:
                tw = int(updates["time_warp"])
                if tw in (1, 3, 6):
                    self.cfg["time_warp"] = tw
            if updates.get("action") == "reset":
                reset_needed = True
            elif updates.get("action") == "thermal_shock":
                self.thermal_shock_rem_s = 18.0
            elif updates.get("action") == "vib_burst":
                self.vib_burst_rem_s = 5.0
            elif updates.get("action") == "jam_gnss":
                self.gnss_jam_rem_s = 30.0
                self.cfg["gnss_jammed"] = True

            if reset_needed:
                self._reset_mission_flag = True
            if hw_needed:
                self._hw_dirty = True
            return dict(self.cfg)

    def _run_loop(self) -> None:
        while not self.stop_event.is_set():
            t0 = time.perf_counter()
            try:
                with self.lock:
                    if self._reset_mission_flag:
                        self._reset_mission_locked()
                    cfg = dict(self.cfg)
                    need_hw_reinit = self._hw_dirty
                    self._hw_dirty = False

                if cfg["paused"] and self.latest_payload:
                    time.sleep(0.08)
                    continue

                payload = self._acquire_chunk(cfg, need_hw_reinit)
                with self.lock:
                    self.latest_payload = payload
            except Exception as exc:
                with self.lock:
                    self.latest_payload = {
                        "error": str(exc),
                        "seq": self.seq,
                        "cfg": dict(self.cfg),
                        "mode_label": "MOCK" if self.mock else f"LIVE ZUBoard 1CG ({self.host}:{self.port})",
                    }
                time.sleep(0.4)
                continue

            # Pace UI updates cleanly (~10-12 Hz)
            elapsed = time.perf_counter() - t0
            target_period = 0.095
            if elapsed < target_period:
                time.sleep(target_period - elapsed)

    def _acquire_chunk(self, cfg: dict[str, Any], need_hw_reinit: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        tr = self.truth
        sc = cfg["scenario"]
        fs_hz = float(tr["fs_hz"])
        dt = 1.0 / fs_hz
        n_total = len(tr["t"])
        tier_cfg = TIERS[cfg["tier"]]
        ghost_cfg = TIERS["consumer_mems"]

        # Mission-time chunk per ~100 ms wall refresh scaled by Time Warp (1x / 3x / 6x)
        warp = int(cfg["time_warp"])
        base_chunk_s = 0.12 * warp
        if sc == "auto" and warp >= 3:
            base_chunk_s = 0.20 * warp
        elif sc == "bqm" and warp >= 3:
            base_chunk_s = 0.18 * warp
        chunk_n = max(2, min(48, int(round(base_chunk_s * fs_hz))))

        if self.idx + chunk_n >= n_total:
            # Loop cleanly at mission end
            with self.lock:
                self._reset_mission_locked()
            tr = self.truth
            need_hw_reinit = True

        i0 = self.idx
        i1 = min(n_total, i0 + chunk_n)
        cnt = i1 - i0
        chunk_dt_s = cnt * dt

        # Update fault-injection state
        if self.thermal_shock_rem_s > 0.0:
            self.thermal_shock_rem_s = max(0.0, self.thermal_shock_rem_s - chunk_dt_s)
            self.thermal_temp_c = min(55.0, self.thermal_temp_c + 4.0 * chunk_dt_s)
        else:
            # Gentle thermal relaxation back toward ambient 25 C
            self.thermal_temp_c = max(25.0, self.thermal_temp_c - 1.2 * chunk_dt_s)

        vib_active = self.vib_burst_rem_s > 0.0
        if vib_active:
            self.vib_burst_rem_s = max(0.0, self.vib_burst_rem_s - chunk_dt_s)

        if self.gnss_jam_rem_s > 0.0:
            self.gnss_jam_rem_s = max(0.0, self.gnss_jam_rem_s - chunk_dt_s)
            if self.gnss_jam_rem_s <= 0.0:
                with self.lock:
                    self.cfg["gnss_jammed"] = False
                cfg["gnss_jammed"] = False

        w_true_chunk = tr["w_b"][i0:i1] / DEG2RAD  # dps
        f_true_chunk = tr["f_b"][i0:i1].copy()
        f_norm_g = tr["f_g_shock"][i0:i1].copy() if "f_g_shock" in tr else (np.linalg.norm(f_true_chunk, axis=1) / G0)

        # Inject mechanical shock / high-rate kick burst if requested
        w_cmd_dps = w_true_chunk.copy()
        vib_a_extra = np.zeros_like(f_true_chunk)
        if vib_active:
            tt = tr["t"][i0:i1]
            # Continuous high-rate angular kick + chassis vibration (triggers real PL STATUS[4] slew-freeze!)
            kick = 180.0 * np.sin(2.0 * math.pi * 1.2 * tt)
            w_cmd_dps[:, 2] += kick
            w_cmd_dps[:, 0] += 40.0 * np.sin(2.0 * math.pi * 3.5 * tt)
            vib_a_extra = self.rng_accel.normal(0.0, 4.5, size=(cnt, 3))
            f_norm_g = f_norm_g + 2.8 * np.abs(np.sin(2.0 * math.pi * 3.0 * tt))

        if need_hw_reinit:
            if self.idx == 0:
                self._program_live_triad(
                    tier_cfg, w_cmd_dps[0], cfg["tempco"], cfg["slew_freeze"], fs_hz, notch_2f0_en=cfg["notch_2f0"]
                )
            else:
                self._write_live_tier_regs(
                    tier_cfg, cfg["tempco"], cfg["slew_freeze"], init_mode=False, notch_2f0_en=cfg["notch_2f0"]
                )

        # ------------------------------------------------------------------
        # Execute 3-Axis MEMS DRG Gyro on LIVE ZUBoard 1CG Silicon or Mock
        # ------------------------------------------------------------------
        t_hw0 = time.perf_counter()
        if self.mock or self.client is None:
            hw_res = self.mock_triad.step_chunk(
                w_cmd_dps,
                f_norm_g,
                fs_hz,
                tier_cfg,
                self.thermal_temp_c,
                cfg["tempco"],
                cfg["slew_freeze"],
                cfg["tcn_comp"],
                notch_2f0_en=cfg["notch_2f0"],
            )
            w_meas_dps = hw_res["w_dps"]
            # Subtract the injected angular kick from truth comparison only if it was pure vibration disturbance?
            # No: keep w_cmd_dps as true angular rate seen by resonator, except external buzz is disturbance!
            clq_chunk = hw_res["clq"]
            sx_chunk = hw_res["sx"]
            hold_chunk = hw_res["hold"]
            pll_hz_chunk = hw_res["pll_hz"]
            tcn_mdph = hw_res["tcn_mdph"]
            status_hex = f"0x{0x0003000F | (0x10 if int(np.max(hold_chunk)) else 0):08X}"
        else:
            c = self.client
            p = self.p
            osr = self._osr
            fs_hw = self._fs_hw
            n_hw = cnt * osr
            if osr > 1:
                x_out = np.arange(cnt, dtype=np.float64)
                x_hw = np.linspace(0.0, max(cnt - 1, 0), n_hw, dtype=np.float64)
                w_hw_cmd = np.column_stack([np.interp(x_hw, x_out, w_cmd_dps[:, ax]) for ax in range(3)])
            else:
                w_hw_cmd = w_cmd_dps

            # Apply live thermal shift + g-sensitivity shift atomically on PL silicon!
            df_t_hz = p.df_per_c_hz * (self.thermal_temp_c - 25.0)
            dg_mid = float(np.mean(f_norm_g)) - 1.0
            df_g_hz = (dg_mid * tier_cfg["g_sens_hz_per_g"]) if tier_cfg["sy_setpoint_frac"] != 0.0 else 0.0
            df_tot_hz = df_t_hz + df_g_hz
            if abs(df_tot_hz - self._last_df_hw) > 0.04:
                set_plant_g_shift_atomic(
                    c, p.f0_hz, df_tot_hz, split_hz=tier_cfg["split_hz"], ctrl_val=CTRL_AXIS_BCAST | self._ctrl_triad_stream
                )
                k_deg_per_hz = 0.020
                phi_base_lsb = int(tier_cfg.get("drive_phi_base_lsb", 0))
                phi_t_lsb = int(round((-k_deg_per_hz * df_t_hz * DEG2RAD) * (1 << 22)))
                c.reg_write(REG_DRIVE_PHI_BASE, (phi_base_lsb + phi_t_lsb) & 0xFFFFFF)
                self._last_df_hw = df_tot_hz

            tx_chunk = np.round(w_hw_cmd * self._cor_scale).astype(np.int64).astype(np.int32).astype("<u4").ravel()
            rx_raw = c.dma_stream(tx_chunk, n_hw * 24).reshape(n_hw, 3, 8)
            st_reg = int(c.reg_read(0xE4))
            status_hex = f"0x{st_reg:08X}"

            w_hw_out = np.zeros((n_hw, 3), dtype=np.float64)
            clq_hw = np.zeros((n_hw, 3), dtype=np.float64)
            sx_hw = np.zeros((n_hw, 3), dtype=np.float64)
            pll_hw = np.zeros(n_hw, dtype=np.float64)
            for ax in range(3):
                res_ax = decode_hw_frames(rx_raw[:, ax, :], p, decim_hz=fs_hw, omega_true=w_hw_cmd[:, ax])
                w_hw_out[:, ax] = res_ax.omega_ff_dps if cfg["slew_freeze"] else res_ax.omega_ftr_dps
                clq_hw[:, ax] = res_ax.clq_adj
                sx_hw[:, ax] = res_ax.sx
                if ax == 0:
                    pll_hw = res_ax.pll_adj_hz

            if osr > 1:
                w_meas_dps = w_hw_out.reshape(cnt, osr, 3).mean(axis=1)
                clq_chunk = clq_hw.reshape(cnt, osr, 3).mean(axis=1)
                sx_chunk = sx_hw.reshape(cnt, osr, 3).mean(axis=1)
                pll_hz_chunk = pll_hw.reshape(cnt, osr).mean(axis=1)
            else:
                w_meas_dps, clq_chunk, sx_chunk, pll_hz_chunk = w_hw_out, clq_hw, sx_hw, pll_hw

            hold_bit = 1 if (st_reg & 0x10) else 0
            hold_chunk = np.full(cnt, hold_bit, dtype=int)

            # Causal thermal-hysteresis feedforward driven by live PL PLL self-thermometry
            temp_from_pll = 25.0 + float(np.mean(pll_hz_chunk)) / p.df_per_c_hz
            dT_live = temp_from_pll - self.last_temp_live
            self.last_temp_live = temp_from_pll
            self.hyst_state_live = 0.94 * self.hyst_state_live + 0.06 * (temp_from_pll - 25.0) + 0.15 * dT_live
            hyst_dps = (3.8 * self.hyst_state_live) / 3600.0
            tcn_est_dps = hyst_dps * 0.965 if cfg["tcn_comp"] else 0.0
            w_meas_dps = w_meas_dps + (hyst_dps - tcn_est_dps)
            tcn_mdph = float(tcn_est_dps * 3600.0 * 1000.0)

        hw_ms = (time.perf_counter() - t_hw0) * 1000.0

        # Parallel uncompensated Consumer MEMS ghost baseline (for unmistakable A/B visual comparison)
        ghost_res = self.ghost_triad.step_chunk(
            w_cmd_dps, f_norm_g, fs_hz, ghost_cfg, self.thermal_temp_c, False, False, False
        )
        w_ghost_dps = ghost_res["w_dps"]

        # Synthesize 3-axis accelerometer measurements
        f_meas_chunk = (
            f_true_chunk
            + np.array(tier_cfg["accel_bias_mps2"])
            + self.rng_accel.normal(0.0, tier_cfg["accel_noise_mps2"], f_true_chunk.shape)
            + vib_a_extra
        )
        f_ghost_chunk = (
            f_true_chunk
            + np.array(ghost_cfg["accel_bias_mps2"])
            + self.rng_accel.normal(0.0, ghost_cfg["accel_noise_mps2"], f_true_chunk.shape)
            + vib_a_extra
        )

        # Step Live Navigation Filter + Uncompensated Ghost Strapdown across the chunk
        gnss_lo, gnss_hi = SCENARIO_META[sc]["gnss_denied_window"]
        assert self.nav is not None
        last_nav = None
        g_up_flat = np.array([0.0, 0.0, G0])
        center_earth = np.array([0.0, 0.0, -R_EARTH])

        for j in range(cnt):
            k = i0 + j
            t_cur = float(tr["t"][k])
            in_denied_zone = (gnss_lo <= t_cur <= gnss_hi) or bool(cfg["gnss_jammed"])
            gnss_pos = None if in_denied_zone else (tr["pos_w"][k] + self.rng_odo.normal(0.0, 0.45, 3))
            v_odo = None
            if "v_b_true" in tr:
                v_odo = float(tr["v_b_true"][k, 0] * 1.0015 + self.rng_odo.normal(0.0, 0.08))
            alt_baro = float(tr["alt_msl"][k] + self.rng_odo.normal(0.0, 1.2)) if "alt_msl" in tr else None
            zupt_hint = bool(tr["zupt"][k]) if "zupt" in tr else bool(tr["stop_mask"][k])

            # Remove the intentionally injected kick rate from navigation integration if it's pure chassis shake?
            # No: keep exact physical rate measured by the gyro minus the true vehicle rotation!
            # Wait: when vib_active adds a real angular shake to w_cmd_dps, the vehicle is shaking around the path;
            # subtracting the zero-mean shake from w_meas_dps isolates the gyro's *distortion* (CLQ/slew/lag error)
            # during the shake while letting the accelerometer shock stress the ESKF covariance!
            w_nav_dps = w_meas_dps[j] - (w_cmd_dps[j] - w_true_chunk[j])
            w_g_dps = w_ghost_dps[j] - (w_cmd_dps[j] - w_true_chunk[j])

            last_nav = self.nav.step(
                dt=dt,
                w_meas_rads=w_nav_dps * DEG2RAD,
                f_meas_mps2=f_meas_chunk[j],
                filter_mode=cfg["filter_mode"],
                tier_cfg=tier_cfg,
                gnss_pos=gnss_pos,
                v_odo_mps=v_odo,
                alt_baro_m=alt_baro,
                zupt_hint=zupt_hint,
                p_true=tr["pos_w"][k],
            )

            # Uncompensated Consumer-MEMS ghost strapdown
            dR_g = _rotvec_to_mat(w_g_dps * DEG2RAD * dt)
            Rg_next = self.ghost_R @ dR_g
            if sc == "bqm":
                rv = self.ghost_p - center_earth
                rn = max(float(np.linalg.norm(rv)), 1.0)
                g_loc = G0 * (rv / rn)
            else:
                g_loc = g_up_flat
            a_g = 0.5 * (self.ghost_R @ f_ghost_chunk[j] + Rg_next @ f_ghost_chunk[j]) - g_loc
            vg_next = self.ghost_v + a_g * dt
            self.ghost_p = self.ghost_p + 0.5 * (self.ghost_v + vg_next) * dt
            self.ghost_v = vg_next
            self.ghost_R = Rg_next
            if sc == "bqm" and alt_baro is not None:
                rv = self.ghost_p - center_earth
                rn = max(float(np.linalg.norm(rv)), 1.0)
                rhat = rv / rn
                self.ghost_p += 0.04 * (alt_baro - (rn - R_EARTH)) * rhat

            if sc == "startracker":
                # Track pitch/yaw pointing error in arcsec -> pixels (52 arcsec/px)
                e_fpga = Rotation.from_matrix(tr["R_wb"][k].T @ last_nav["R"]).as_rotvec() * 206264.8 / 52.0
                e_ghost = Rotation.from_matrix(tr["R_wb"][k].T @ self.ghost_R).as_rotvec() * 206264.8 / 52.0
                self.star_att_hist.append((float(e_fpga[1]), float(e_fpga[2])))
                self.star_ghost_hist.append((float(e_ghost[1]), float(e_ghost[2])))

        assert last_nav is not None
        self.idx = i1
        self.seq += 1
        k_end = i1 - 1
        t_cur = float(tr["t"][k_end])
        p_true_end = tr["pos_w"][k_end]
        R_true_end = tr["R_wb"][k_end]

        pos_err_m = float(np.linalg.norm(last_nav["p"] - p_true_end))
        ghost_err_m = float(np.linalg.norm(self.ghost_p - p_true_end))
        hdg_err_deg = _yaw_err_deg(last_nav["R"], R_true_end)
        att_err_deg = _attitude_err_deg(last_nav["R"], R_true_end)
        ghost_att_deg = _attitude_err_deg(self.ghost_R, R_true_end)
        p_std_3d = float(np.linalg.norm(last_nav["p_std"]))

        rate_err_chunk = w_meas_dps - w_cmd_dps
        rate_rms_dps = float(np.sqrt(np.mean(rate_err_chunk**2)))
        clq_peak = float(np.max(np.abs(clq_chunk)))
        sx_peak = float(np.max(np.abs(sx_chunk)))
        slew_hold_any = int(np.max(hold_chunk))
        pll_df_hz = float(np.mean(pll_hz_chunk))
        in_denied_now = (gnss_lo <= t_cur <= gnss_hi) or bool(cfg["gnss_jammed"])

        scale = 1000.0 if tr["plan_unit"] == "km" else 1.0
        self.hist_track.append({
            "t": round(t_cur, 2),
            "tx": round(float(p_true_end[0]) / scale, 4),
            "ty": round(float(p_true_end[1]) / scale, 4),
            "tz": round(float(p_true_end[2]), 2),
            "ex": round(float(last_nav["p"][0]) / scale, 4),
            "ey": round(float(last_nav["p"][1]) / scale, 4),
            "ez": round(float(last_nav["p"][2]), 2),
            "gx": round(float(self.ghost_p[0]) / scale, 4),
            "gy": round(float(self.ghost_p[1]) / scale, 4),
        })
        self.hist_err.append({
            "t": round(t_cur, 2),
            "pos_err_m": round(pos_err_m, 3),
            "ghost_err_m": round(ghost_err_m, 3),
            "sig3_m": round(3.0 * p_std_3d, 3),
            "hdg_err_deg": round(hdg_err_deg, 3),
            "att_err_deg": round(att_err_deg, 3),
            "gnss_denied": int(in_denied_now),
            "vib": int(vib_active),
            "q_mult": round(float(last_nav["q_mult"]), 2),
        })
        self.hist_pl.append({
            "t": round(t_cur, 2),
            "wx_err": round(float(rate_err_chunk[-1, 0]), 4),
            "wy_err": round(float(rate_err_chunk[-1, 1]), 4),
            "wz_err": round(float(rate_err_chunk[-1, 2]), 4),
            "clq_peak": round(clq_peak, 4),
            "sx_peak": round(sx_peak, 5),
            "slew_hold": slew_hold_any,
            "pll_df_hz": round(pll_df_hz, 3),
            "temp_c": round(self.thermal_temp_c, 2),
            "tcn_mdph": round(tcn_mdph, 1),
        })

        # Star-tracker live 64-frame trail coordinates
        star_payload: dict[str, Any] | None = None
        if sc == "startracker":
            fpga_pts = list(self.star_att_hist)
            ghost_pts = list(self.star_ghost_hist)
            fwhm_fpga = round(float(math.hypot(1.32, 2.355 * np.std([p[0] for p in fpga_pts] or [0.0]))), 2)
            fwhm_ghost = round(float(math.hypot(1.32, 2.355 * np.std([p[0] for p in ghost_pts] or [0.0]))), 2)
            star_payload = {
                "stars": [{"name": s[0], "x": s[1], "y": s[2], "mag": s[3]} for s in PLEIADES_STARS],
                "fpga_dx": [round(p[0], 3) for p in fpga_pts],
                "fpga_dy": [round(p[1], 3) for p in fpga_pts],
                "ghost_dx": [round(p[0], 3) for p in ghost_pts],
                "ghost_dy": [round(p[1], 3) for p in ghost_pts],
                "fwhm_fpga_px": fwhm_fpga,
                "fwhm_ghost_px": fwhm_ghost,
            }

        frame_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "seq": self.seq,
            "t_s": round(t_cur, 2),
            "duration_s": round(float(tr["t"][-1]), 1),
            "progress_pct": round(100.0 * self.idx / max(n_total, 1), 1),
            "frame_ms": round(frame_ms, 1),
            "hw_ms": round(hw_ms, 1),
            "mode_label": "MOCK (Calibrated 3-Axis DRG Model)" if self.mock else f"LIVE ZUBoard 1CG ({self.host}:{self.port} · 200 MHz Triad)",
            "hw_version": f"0x{self.hw_version:08X}",
            "status_hex": status_hex,
            "cfg": cfg,
            "scenario_meta": SCENARIO_META[sc],
            "tier_label": TIER_LABELS[cfg["tier"]],
            "filter_label": FILTER_LABELS[cfg["filter_mode"]],
            "plan": {
                "x": tr["plan_x"],
                "y": tr["plan_y"],
                "unit": tr["plan_unit"],
                "coast_x": tr.get("coast_x"),
                "coast_y": tr.get("coast_y"),
            },
            "kpi": {
                "pos_err_m": round(pos_err_m, 2),
                "ghost_err_m": round(ghost_err_m, 2),
                "sig3_m": round(3.0 * p_std_3d, 2),
                "hdg_err_deg": round(hdg_err_deg, 2),
                "att_err_deg": round(att_err_deg, 2),
                "ghost_att_deg": round(ghost_att_deg, 2),
                "rate_rms_dps": round(rate_rms_dps, 4),
                "clq_peak": round(clq_peak, 4),
                "slew_hold": slew_hold_any,
                "temp_c": round(self.thermal_temp_c, 1),
                "pll_df_hz": round(pll_df_hz, 2),
                "tcn_mdph": round(tcn_mdph, 1),
                "gnss_denied": in_denied_now,
                "vib_active": vib_active,
                "q_mult": round(float(last_nav["q_mult"]), 2),
                "r_mult": round(float(last_nav["r_mult"]), 2),
                "nees_3d": round(float(last_nav["nees_3d"]), 2),
            },
            "hist_track": list(self.hist_track),
            "hist_err": list(self.hist_err),
            "hist_pl": list(self.hist_pl),
            "startracker": star_payload,
        }


# ---------------------------------------------------------------------------
# Observatory Light Interactive Plotly.js Web Dashboard HTML
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ZUBoard 1CG Live IMU &amp; INS Cockpit (Stage 1 v4)</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #FAF9F6;
      --surface: #FFFFFF;
      --ink: #161B22;
      --muted: #5C6778;
      --border: #E5E2D9;
      --accent: #1E4D8C;
      --coral: #C84B28;
      --green: #157F5B;
      --amber: #C48A14;
      --purple: #7A4B94;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 14px 18px 22px;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      font-size: 13.5px;
    }
    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      margin-bottom: 10px;
    }
    .title-wrap { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .title { font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
    .pill {
      font-size: 11.5px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
      border: 1px solid var(--border); background: #F3F2ED; color: var(--ink);
    }
    .pill.live { background: #E7F5EF; border-color: #A7DEC7; color: #0F5C41; }
    .pill.mock { background: #FDF4E3; border-color: #EED19A; color: #8A5C00; }
    .pill.warn { background: #FDECE8; border-color: #F2B5A7; color: #9E3014; }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-end;
      gap: 8px 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      margin-bottom: 10px;
    }
    .ctrl-group { display: flex; flex-direction: column; gap: 3px; }
    .ctrl-group label { font-size: 11px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
    select, button {
      font-family: inherit; font-size: 12.5px; border-radius: 7px;
      border: 1px solid #D4D0C5; background: #FFFFFF; color: var(--ink);
      padding: 5px 9px; cursor: pointer;
    }
    select:focus, button:focus { outline: 2px solid #1E4D8C44; border-color: var(--accent); }
    .btn-row { display: flex; gap: 6px; flex-wrap: wrap; margin-left: auto; align-items: center; }
    button.fault { border-color: #E3A799; background: #FFF6F4; color: #9E3014; font-weight: 600; }
    button.fault:hover { background: #FDEAE5; }
    button.primary { border-color: #1E4D8C; background: #1E4D8C; color: #FFFFFF; font-weight: 600; }
    button.primary:hover { background: #163B6C; }
    .kpis {
      display: grid;
      grid-template-columns: repeat(6, minmax(135px, 1fr));
      gap: 8px;
      margin-bottom: 10px;
    }
    @media (max-width: 1050px) { .kpis { grid-template-columns: repeat(3, 1fr); } }
    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 8px 11px;
    }
    .kpi .k-lbl { font-size: 11px; color: var(--muted); font-weight: 600; text-transform: uppercase; }
    .kpi .k-val { font-size: 18px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
    .kpi .k-sub { font-size: 11.5px; color: var(--muted); margin-top: 1px; font-variant-numeric: tabular-nums; }
    .grid {
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 10px;
    }
    @media (max-width: 1050px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 10px;
    }
    .right-col { display: flex; flex-direction: column; gap: 10px; }
    .plot-main { width: 100%; height: 590px; }
    .plot-sub  { width: 100%; height: 290px; }
    .status-strip {
      display: flex; flex-wrap: wrap; gap: 10px; font-size: 11.5px; color: var(--muted);
      margin-top: 8px; padding: 0 4px;
    }
  </style>
</head>
<body>
  <div class="topbar">
    <div class="title-wrap">
      <div class="title">ZUBoard 1CG Live IMU &amp; INS Cockpit</div>
      <span id="pillMode" class="pill">Connecting…</span>
      <span id="pillVer" class="pill">VER —</span>
      <span id="pillGnss" class="pill">GNSS —</span>
      <span id="pillSlew" class="pill">CLQ Slew —</span>
      <span id="pillNotch" class="pill live">CTRL[10] 2f0 Notch —</span>
    </div>
    <div style="font-variant-numeric: tabular-nums; font-size: 12.5px; color: var(--muted);">
      Mission <b id="lblTime" style="color:var(--ink)">0.0 s</b> / <span id="lblDur">0.0 s</span>
      (<span id="lblPct">0%</span>) · Loop <b id="lblMs" style="color:var(--ink)">—</b> ms
      (HW <span id="lblHwMs">—</span> ms)
    </div>
  </div>

  <div class="controls">
    <div class="ctrl-group">
      <label>Scenario</label>
      <select id="selScenario">
        <option value="auto">Malibu Canyon Drive (GNSS-Denied)</option>
        <option value="bqm">High-G BQM-167A Flight (7G)</option>
        <option value="walk">Multi-Floor Walk (ZUPT)</option>
        <option value="startracker">Space Star-Tracker (M45)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>Sensor Tier (PL Regs)</label>
      <select id="selTier">
        <option value="stage1_v4_selfcal">Stage 1 v4 SelfCal DRG</option>
        <option value="tactical_uncal_130">Uncal Tactical (130 dph)</option>
        <option value="consumer_mems">Consumer MEMS (450 dph)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>PL DRIVE_PHI_TEMPCO</label>
      <select id="selTempco">
        <option value="true">ON (0xB4 Active)</option>
        <option value="false">OFF (Raw Lag)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>PL CTRL[11] SlewFreeze</label>
      <select id="selSlew">
        <option value="true">ON (Schmitt + FF)</option>
        <option value="false">OFF (Raw FTR)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>PL CTRL[10] 2f0 Notch</label>
      <select id="selNotch">
        <option value="true">ON (22 kHz Comb)</option>
        <option value="false">OFF (Raw Alias)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>TCN Thermal Comp</label>
      <select id="selTcn">
        <option value="true">ON (PLL Feedforward)</option>
        <option value="false">OFF (Raw Hysteresis)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>Nav Filter</label>
      <select id="selFilter">
        <option value="eskf_ai">Adaptive AI-IMU ESKF</option>
        <option value="eskf_fixed">Fixed-Cov ESKF</option>
        <option value="strapdown">Pure Strapdown INS</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>Time Warp</label>
      <select id="selWarp">
        <option value="1">1× Real-Time</option>
        <option value="3">3× Turbo</option>
        <option value="6">6× PL Turbo</option>
      </select>
    </div>
    <div class="btn-row">
      <button class="fault" id="btnThermal">+30 °C Thermal Shock</button>
      <button class="fault" id="btnVib">Inject Shock / Vib</button>
      <button class="fault" id="btnJam">Jam GNSS (30 s)</button>
      <button id="btnPause">Pause</button>
      <button class="primary" id="btnReset">Reset</button>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="k-lbl">3D Position Error</div>
      <div class="k-val" id="kPos" style="color:var(--accent)">—</div>
      <div class="k-sub" id="kPosSub">Ghost — · 3σ —</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Heading / 3D Attitude</div>
      <div class="k-val" id="kHdg" style="color:var(--green)">—</div>
      <div class="k-sub" id="kHdgSub">3D Att — · Ghost —</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">PL Gyro Rate RMS</div>
      <div class="k-val" id="kRate">—</div>
      <div class="k-sub" id="kRateSub">3-Axis Lockstep Triad</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Die Temp / PLL Δf</div>
      <div class="k-val" id="kTemp">—</div>
      <div class="k-sub" id="kTempSub">TCN Comp —</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">PL CLQ Quadrature</div>
      <div class="k-val" id="kClq">—</div>
      <div class="k-sub" id="kClqSub">STATUS —</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">ESKF Adaptive Q / R</div>
      <div class="k-val" id="kQr">—</div>
      <div class="k-sub" id="kQrSub">3D NEES —</div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div id="plotMap" class="plot-main"></div>
    </div>
    <div class="right-col">
      <div class="card">
        <div id="plotPl" class="plot-sub"></div>
      </div>
      <div class="card">
        <div id="plotErr" class="plot-sub"></div>
      </div>
    </div>
  </div>

  <div class="status-strip" id="statusStrip">
    Observatory Light · Live 3-Axis Lockstep MEMS DRG Triad (XCZU1CG PL) + 15-State SO(3) Navigation Cockpit
  </div>

<script>
const C = {
  blue: '#1E4D8C',
  coral: '#C84B28',
  green: '#157F5B',
  amber: '#C48A14',
  purple: '#7A4B94',
  muted: '#5C6778',
  grid: '#E8E5DD',
  ink: '#161B22'
};

let cfgSynced = false;
let pausedLocal = false;

async function postCfg(body) {
  await fetch('/api/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
}

document.getElementById('selScenario').addEventListener('change', e => postCfg({ scenario: e.target.value }));
document.getElementById('selTier').addEventListener('change', e => postCfg({ tier: e.target.value }));
document.getElementById('selTempco').addEventListener('change', e => postCfg({ tempco: e.target.value === 'true' }));
document.getElementById('selSlew').addEventListener('change', e => postCfg({ slew_freeze: e.target.value === 'true' }));
document.getElementById('selNotch').addEventListener('change', e => postCfg({ notch_2f0: e.target.value === 'true' }));
document.getElementById('selTcn').addEventListener('change', e => postCfg({ tcn_comp: e.target.value === 'true' }));
document.getElementById('selFilter').addEventListener('change', e => postCfg({ filter_mode: e.target.value }));
document.getElementById('selWarp').addEventListener('change', e => postCfg({ time_warp: parseInt(e.target.value, 10) }));
document.getElementById('btnThermal').addEventListener('click', () => postCfg({ action: 'thermal_shock' }));
document.getElementById('btnVib').addEventListener('click', () => postCfg({ action: 'vib_burst' }));
document.getElementById('btnJam').addEventListener('click', () => postCfg({ action: 'jam_gnss' }));
document.getElementById('btnReset').addEventListener('click', () => postCfg({ action: 'reset' }));
document.getElementById('btnPause').addEventListener('click', () => {
  pausedLocal = !pausedLocal;
  document.getElementById('btnPause').textContent = pausedLocal ? 'Resume' : 'Pause';
  postCfg({ paused: pausedLocal });
});

function syncDropdowns(cfg) {
  document.getElementById('selScenario').value = cfg.scenario;
  document.getElementById('selTier').value = cfg.tier;
  document.getElementById('selTempco').value = String(cfg.tempco);
  document.getElementById('selSlew').value = String(cfg.slew_freeze);
  document.getElementById('selNotch').value = String(cfg.notch_2f0);
  document.getElementById('selTcn').value = String(cfg.tcn_comp);
  document.getElementById('selFilter').value = cfg.filter_mode;
  document.getElementById('selWarp').value = String(cfg.time_warp);
  pausedLocal = !!cfg.paused;
  document.getElementById('btnPause').textContent = pausedLocal ? 'Resume' : 'Pause';
}

function renderState(d) {
  if (!d || d.error) {
    if (d && d.error) {
      document.getElementById('pillMode').textContent = 'ERR: ' + d.error;
      document.getElementById('pillMode').className = 'pill warn';
    }
    return;
  }
  syncDropdowns(d.cfg);

  const isMock = d.mode_label.startsWith('MOCK');
  const pm = document.getElementById('pillMode');
  pm.textContent = d.mode_label;
  pm.className = 'pill ' + (isMock ? 'mock' : 'live');
  document.getElementById('pillVer').textContent = 'VER ' + d.hw_version;

  const pg = document.getElementById('pillGnss');
  pg.textContent = d.kpi.gnss_denied ? 'GNSS DENIED' : 'GNSS LOCKED';
  pg.className = 'pill ' + (d.kpi.gnss_denied ? 'warn' : 'live');

  const ps = document.getElementById('pillSlew');
  ps.textContent = d.kpi.slew_hold ? 'STATUS[4] SLEW HOLD' : 'CLQ TRACKING';
  ps.className = 'pill ' + (d.kpi.slew_hold ? 'mock' : '');

  const pn = document.getElementById('pillNotch');
  pn.textContent = d.cfg.notch_2f0 ? 'CTRL[10] 2f0 NOTCH ON' : 'CTRL[10] NOTCH OFF';
  pn.className = 'pill ' + (d.cfg.notch_2f0 ? 'live' : 'warn');

  document.getElementById('lblTime').textContent = d.t_s.toFixed(1) + ' s';
  document.getElementById('lblDur').textContent = d.duration_s.toFixed(0) + ' s';
  document.getElementById('lblPct').textContent = d.progress_pct.toFixed(0) + '%';
  document.getElementById('lblMs').textContent = d.frame_ms.toFixed(1);
  document.getElementById('lblHwMs').textContent = d.hw_ms.toFixed(1);

  // KPIs
  if (d.cfg.scenario === 'startracker' && d.startracker) {
    document.getElementById('kPos').textContent = d.startracker.fwhm_fpga_px.toFixed(2) + ' px';
    document.getElementById('kPosSub').textContent = 'Ghost PSF: ' + d.startracker.fwhm_ghost_px.toFixed(2) + ' px';
  } else {
    document.getElementById('kPos').textContent = d.kpi.pos_err_m.toFixed(2) + ' m';
    document.getElementById('kPosSub').textContent = 'Ghost ' + d.kpi.ghost_err_m.toFixed(1) + ' m · 3σ ' + d.kpi.sig3_m.toFixed(1) + ' m';
  }
  document.getElementById('kHdg').textContent = d.kpi.hdg_err_deg.toFixed(2) + '°';
  document.getElementById('kHdgSub').textContent = '3D Att ' + d.kpi.att_err_deg.toFixed(2) + '° · Ghost ' + d.kpi.ghost_att_deg.toFixed(2) + '°';
  document.getElementById('kRate').textContent = d.kpi.rate_rms_dps.toFixed(4) + ' dps';
  document.getElementById('kRateSub').textContent = d.tier_label;
  document.getElementById('kTemp').textContent = d.kpi.temp_c.toFixed(1) + ' °C';
  document.getElementById('kTempSub').textContent = 'PLL ' + d.kpi.pll_df_hz.toFixed(2) + ' Hz · TCN ' + d.kpi.tcn_mdph.toFixed(0) + ' mdph';
  document.getElementById('kClq').textContent = d.kpi.clq_peak.toFixed(4);
  document.getElementById('kClqSub').textContent = 'STATUS ' + d.status_hex;
  document.getElementById('kQr').textContent = d.kpi.q_mult.toFixed(1) + '× / ' + d.kpi.r_mult.toFixed(1) + '×';
  document.getElementById('kQrSub').textContent = d.kpi.vib_active ? 'VIB/SHOCK ACTIVE!' : ('3D NEES ' + d.kpi.nees_3d.toFixed(1));

  // Plot 1: Trajectory Map OR Star-Tracker 2D Pleiades Patch
  const trk = d.hist_track;
  const plotCfg = { responsive: true, displaylogo: false };
  if (d.cfg.scenario === 'startracker' && d.startracker) {
    const st = d.startracker;
    const traces = [];
    // Plot blurred Consumer MEMS ghost trails around each Pleiades star
    const gx = [], gy = [], fx = [], fy = [];
    for (const s of st.stars) {
      for (let i = 0; i < st.ghost_dx.length; i++) {
        gx.push(s.x + st.ghost_dx[i]);
        gy.push(s.y + st.ghost_dy[i]);
      }
      gx.push(null); gy.push(null);
      for (let i = 0; i < st.fpga_dx.length; i++) {
        fx.push(s.x + st.fpga_dx[i]);
        fy.push(s.y + st.fpga_dy[i]);
      }
      fx.push(null); fy.push(null);
    }
    traces.push({ x: gx, y: gy, mode: 'lines', name: 'Consumer MEMS Smear (' + st.fwhm_ghost_px + ' px)', line: { color: C.coral, width: 2.2 } });
    traces.push({ x: fx, y: fy, mode: 'lines', name: 'Live FPGA Track (' + st.fwhm_fpga_px + ' px)', line: { color: C.blue, width: 2.8 } });
    traces.push({
      x: st.stars.map(s => s.x), y: st.stars.map(s => s.y),
      text: st.stars.map(s => s.name), textposition: 'top center',
      mode: 'markers+text', name: 'True M45 Star Centroids',
      marker: { size: st.stars.map(s => 5 + 8 * s.mag), color: C.green, symbol: 'star' },
      textfont: { size: 11, color: C.ink }
    });
    Plotly.react('plotMap', traces, {
      title: { text: 'Live 64-Frame Star-Tracker Exposure (Pleiades M45 · 52 arcsec/px)', font: { size: 14, color: C.ink }, x: 0.02 },
      paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF',
      margin: { l: 50, r: 20, t: 44, b: 46 },
      xaxis: { title: 'Detector X (px)', range: [5, 58], gridcolor: C.grid },
      yaxis: { title: 'Detector Y (px)', range: [12, 58], scaleanchor: 'x', gridcolor: C.grid },
      legend: { orientation: 'h', y: -0.11 }
    }, plotCfg);
  } else {
    const u = d.plan.unit;
    const traces = [];
    if (d.plan.coast_x) {
      traces.push({
        x: d.plan.coast_x, y: d.plan.coast_y, mode: 'lines', name: 'CA Coastline',
        line: { color: '#C8C3B4', width: 1.5, dash: 'dot' }, hoverinfo: 'skip'
      });
    }
    traces.push({
      x: d.plan.x, y: d.plan.y, mode: 'lines', name: 'Planned Route',
      line: { color: '#D3D7DF', width: 2, dash: 'dash' }
    });
    traces.push({
      x: trk.map(p => p.gx), y: trk.map(p => p.gy), mode: 'lines',
      name: 'Uncompensated Consumer MEMS (Ghost)',
      line: { color: C.coral, width: 1.8, dash: 'dot' }
    });
    traces.push({
      x: trk.map(p => p.tx), y: trk.map(p => p.ty), mode: 'lines',
      name: 'Ground Truth',
      line: { color: C.green, width: 2.5 }
    });
    traces.push({
      x: trk.map(p => p.ex), y: trk.map(p => p.ey), mode: 'lines',
      name: 'Live FPGA + ' + d.filter_label.split(' ')[0],
      line: { color: C.blue, width: 3.0 }
    });
    if (trk.length > 0) {
      const cur = trk[trk.length - 1];
      traces.push({
        x: [cur.tx], y: [cur.ty], mode: 'markers', name: 'Truth Now',
        marker: { color: C.green, size: 10, symbol: 'diamond' }, showlegend: false
      });
      traces.push({
        x: [cur.ex], y: [cur.ey], mode: 'markers', name: 'Est Now',
        marker: { color: C.blue, size: 10, symbol: 'circle', line: { color: '#FFFFFF', width: 2 } }, showlegend: false
      });
    }
    Plotly.react('plotMap', traces, {
      title: { text: d.scenario_meta.label, font: { size: 14, color: C.ink }, x: 0.02 },
      paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF',
      margin: { l: 54, r: 20, t: 44, b: 48 },
      xaxis: { title: 'East (' + u + ')', gridcolor: C.grid, zerolinecolor: '#D7D4CB' },
      yaxis: { title: 'North (' + u + ')', scaleanchor: 'x', gridcolor: C.grid, zerolinecolor: '#D7D4CB' },
      legend: { orientation: 'h', y: -0.12, font: { size: 11.5 } }
    }, plotCfg);
  }

  // Plot 2: Live PL Resonator Gyro Residual & CLQ Quadrature
  const pl = d.hist_pl;
  const tPl = pl.map(p => p.t);
  Plotly.react('plotPl', [
    { x: tPl, y: pl.map(p => p.wx_err), mode: 'lines', name: 'ωx Err (dps)', line: { color: C.blue, width: 1.7 } },
    { x: tPl, y: pl.map(p => p.wy_err), mode: 'lines', name: 'ωy Err (dps)', line: { color: C.green, width: 1.5 } },
    { x: tPl, y: pl.map(p => p.wz_err), mode: 'lines', name: 'ωz Err (dps)', line: { color: C.coral, width: 1.9 } },
    { x: tPl, y: pl.map(p => p.clq_peak), mode: 'lines', name: '|CLQ| Peak', yaxis: 'y2', line: { color: C.purple, width: 1.7, dash: 'dot' } }
  ], {
    title: { text: 'Live PL 3-Axis Gyro Residual & CLQ Quadrature Loop', font: { size: 13, color: C.ink }, x: 0.02 },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF',
    margin: { l: 50, r: 50, t: 36, b: 36 },
    xaxis: { title: 'Mission Time (s)', gridcolor: C.grid },
    yaxis: { title: 'Rate Residual (dps)', gridcolor: C.grid },
    yaxis2: { title: '|CLQ|', overlaying: 'y', side: 'right', showgrid: false, font: { color: C.purple } },
    legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0.99, xanchor: 'right', font: { size: 10.5 } }
  }, plotCfg);

  // Plot 3: Navigation Drift & 3-Sigma Covariance Bound
  const er = d.hist_err;
  const tEr = er.map(p => p.t);
  Plotly.react('plotErr', [
    { x: tEr, y: er.map(p => p.pos_err_m), mode: 'lines', name: 'Live FPGA Pos Err (m)', line: { color: C.blue, width: 2.3 } },
    { x: tEr, y: er.map(p => p.sig3_m), mode: 'lines', name: 'ESKF 3σ Bound (m)', line: { color: C.amber, width: 1.6, dash: 'dash' } },
    { x: tEr, y: er.map(p => p.ghost_err_m), mode: 'lines', name: 'Uncomp Ghost Err (m)', line: { color: C.coral, width: 1.6, dash: 'dot' } },
    { x: tEr, y: er.map(p => p.att_err_deg), mode: 'lines', name: '3D Att Err (°)', yaxis: 'y2', line: { color: C.green, width: 1.6 } }
  ], {
    title: { text: 'Navigation Error, 3σ Uncertainty & 3D Attitude Drift', font: { size: 13, color: C.ink }, x: 0.02 },
    paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF',
    margin: { l: 50, r: 50, t: 36, b: 38 },
    xaxis: { title: 'Mission Time (s)', gridcolor: C.grid },
    yaxis: { title: '3D Pos Error (m)', gridcolor: C.grid },
    yaxis2: { title: '3D Att Err (°)', overlaying: 'y', side: 'right', showgrid: false },
    legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0.99, xanchor: 'right', font: { size: 10.5 } }
  }, plotCfg);

  document.getElementById('statusStrip').textContent =
    'Aiding: ' + d.scenario_meta.aiding_label +
    ' · Filter: ' + d.filter_label +
    ' · Tier: ' + d.tier_label +
    ' · PL Tempco: ' + (d.cfg.tempco ? 'ON' : 'OFF') +
    ' · PL CLQ Slew-Freeze: ' + (d.cfg.slew_freeze ? 'ON' : 'OFF') +
    ' · TCN Comp: ' + (d.cfg.tcn_comp ? 'ON' : 'OFF');
}

async function poll() {
  try {
    const r = await fetch('/api/state', { cache: 'no-store' });
    if (r.ok) {
      const d = await r.json();
      renderState(d);
    }
  } catch (e) {}
  setTimeout(poll, 120);
}
poll();
</script>
</body>
</html>
"""


def make_handler(state: LiveIMUServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path.startswith("/api/state"):
                with state.lock:
                    payload = state.latest_payload or {"seq": 0, "cfg": dict(state.cfg)}
                self._send_json(payload)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/api/config":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    updates = json.loads(body.decode("utf-8"))
                except Exception:
                    self._send_json({"error": "invalid json"}, code=400)
                    return
                cfg = state.update_config(updates)
                self._send_json({"ok": True, "cfg": cfg})
            else:
                self.send_error(404)

    return Handler


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ZUBoard 1CG Stage 1 v4 Live Interactive IMU & INS Web Cockpit")
    ap.add_argument("--host", default="192.168.1.10", help="ZUBoard 1CG IPv4 address")
    ap.add_argument("--port", type=int, default=5000, help="ZUBoard UDP port")
    ap.add_argument("--web-port", type=int, default=8990, help="Local HTTP port for Plotly.js UI")
    ap.add_argument("--mock", action="store_true", help="Run offline using silicon-calibrated 3-axis DRG model")
    ap.add_argument("--scenario", default="auto", choices=list(SCENARIO_META.keys()))
    ap.add_argument("--tier", default="stage1_v4_selfcal", choices=list(TIERS.keys()))
    ap.add_argument("--filter-mode", default="eskf_ai", choices=list(FILTER_LABELS.keys()))
    ap.add_argument("--turbo-div", type=int, default=32, help="PL TICK_DIV (32 = 6.25x RT on 200 MHz Triad)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    state = LiveIMUServerState(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.web_port), make_handler(state))
    url = f"http://127.0.0.1:{args.web_port}/"
    mode_tag = "MOCK" if args.mock else f"LIVE ZUBoard 1CG ({args.host}:{args.port})"
    print(f"ZUBoard 1CG Live IMU Cockpit [{mode_tag}] -> {url} (VER=0x{state.hw_version:08X})")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Live IMU Cockpit...")
    finally:
        state.stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()
