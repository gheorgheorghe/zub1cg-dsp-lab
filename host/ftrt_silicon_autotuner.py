#!/usr/bin/env python3
"""Live-Silicon FTRT Hardware Autotuner (< 30 s on ZUBoard 1CG PL + Cortex-R5F).

Optimizes real hardware control & estimation loops directly on live AMD ZUBoard 1CG
(XCZU1CG) Tier 3 FTRT silicon (270.0 MHz, II=14 3-axis MEMS Triad + 500 MHz Cortex-R5F
32-command batch ring) in under 30 seconds wall-clock:

  Stage A (`cvg_pi`) — PL Fixed-Point Closed-Loop CVG PI & Quadrature Decoupling Gains:
    Optimizes 7 hardware fixed-point registers across all 3 axes simultaneously at
    fs_hil = 125 kHz (154.3x RT resonator fabric):
      [agc_kp, agc_ki, clq_kp, clq_ki, ftr_kp, ftr_ki, clq_decouple_k]
    Evaluates closed-loop FTR rate-tracking RMSE, step overshoot/ringing, scale-factor
    accuracy, Coriolis residual deflection RMS(SX), quadrature leakage RMS(SY) under a
    2.0 Hz mode split, and AGC amplitude lock |VX - 0.95| across a 1.60 s (640-frame @
    400 Hz) multi-axis step + bipolar chirp stimulus (~15 ms/eval on silicon).

  Stage B (`r5f_eskf`) — Bare-Metal Cortex-R5F 15-State SO(3) ESKF + GNC Tuning:
    Optimizes 4 filter noise/prior parameters in log10-space at exact 100 Hz flight-computer
    rate (4,500 steps = 45.00 s pre-blackout -> 16 s transonic blackout -> GNSS multipath
    reacquisition -> RadAlt lock -> hover-slam touchdown) across 2 training seeds driven by
    real silicon-captured gyro residuals + turn-on bias + GNSS multipath:
      [sig_a_nom, sig_g_nom, sig_bg_rw, bg0_std]
    Minimizes composite 3D position RMSE, touchdown miss, post-blackout TVC gimbal kick
    chatter, and filter covariance consistency |NEES - 3.0|, then verifies generalization
    on held-out unseen sensor seeds.

Includes two dependency-free global optimizers (pure NumPy/SciPy):
  - `RankMuCMAES`: Hansen rank-mu + rank-1 Covariance Matrix Adaptation Evolution Strategy
  - `MaternGPUCB`: Gaussian-Process Bayesian Optimization with Matern-5/2 kernel & LCB acquisition
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "host"))

from host.generate_hil_imu_csvs import (
    CTRL_AGC,
    CTRL_AXIS_BCAST,
    CTRL_AXIS_SEL_SHIFT,
    CTRL_CLQ,
    CTRL_FTR,
    CTRL_NOTCH_2F0,
    CTRL_PI_LOAD,
    CTRL_PLL,
    CTRL_RUN,
    CTRL_SOFT_RST,
    CTRL_STATE_LOAD,
    CTRL_STREAM_RATE,
    CTRL_TRIAD_EN,
    REG_CLQ_DECOUPLE_K,
    REG_DRIVE_PHI_BASE,
    REG_DRIVE_PHI_FREQCO,
    REG_NOISE_AMP,
    REG_NOISE_SEED,
    REG_RRW_STEP,
    REG_SLEW_SX_THRESH,
    REG_SY_SETPOINT,
)
from host.gnc_closed_loop import (
    BOOSTER_BLACKOUT_END_NOM_S,
    BOOSTER_BLACKOUT_START_S,
    BOOSTER_RADALT_LOCK_M,
    build_booster_rtls_aero_truth,
)
from host.gyro_dashboard import (
    SMALL_COEFF_FRAC,
    _to_s24,
    _to_s36,
    decode_hw_frames,
    default_lpf_shift_for_fs,
    detect_ftrt_tier,
    pack_rrw_notch_reg,
    tcn_fs_shift_for_fs,
)
from host.imu_client import (
    IMU_CMD_FLAG_BARO_VALID,
    IMU_CMD_FLAG_GNSS_VALID,
    IMU_CMD_FLAG_RESET,
    IMU_NAV_CMD_BYTES,
    IMU_NAV_FLAG_FLEX_NOTCH_EN,
    IMU_NAV_FLAG_GNC_EXT_NAV,
    IMU_NAV_FLAG_GNC_FC_EN,
    IMU_NAV_MAILBOX_BYTES,
    ImuNavCmd,
    ImuNavMailbox,
    pack_imu_nav_cmd,
    parse_imu_nav_mailbox,
)
from host.run_lunar_gnc_mc_silicon import capture_live_silicon_gyro_residuals
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import DEG2RAD, PRESETS

DEFAULT_OUT_JSON = REPO_ROOT / "studies" / "ftrt_autotuner_silicon_bench.json"


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


def pause_hootl_cockpits(ports: tuple[int, ...] = (8990, 8991), paused: bool = True) -> None:
    """Pause or resume local HOOTL web daemons so UDP bursts never interleave."""
    payload = json.dumps({"paused": bool(paused)}).encode("utf-8")
    for port in ports:
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/config",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.2) as resp:
                _ = resp.read()
        except Exception:
            pass


def restore_postboot_1mhz_axes(client: ZUBoardClient) -> None:
    """Restore post-boot 1 MHz single-axis defaults on Axes 1 & 2 for smoke-test compatibility."""
    for ax in (1, 2):
        client.reg_write(0x00, 0x20 | (ax << 13))
        client.reg_write(0x0C, 47244640)
        for off in range(0x54, 0x9C, 4):
            client.reg_write(off, 0)
        client.reg_write(0xB0, 0)
        client.reg_write(0xB4, 0)
    client.reg_write(0x00, 0x1E)


# ============================================================================
# 1. Parameter Bounds & Coordinate Transforms (Unit Cube u in [0, 1]^d)
# ============================================================================


@dataclass(frozen=True)
class ParamSpec:
    name: str
    low: float
    high: float
    log_scale: bool
    unit: str


CVG_PI_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("agc_kp", 25.0, 380.0, True, "Q10.14"),
    ParamSpec("agc_ki", 500.0, 32000.0, True, "1/s"),
    ParamSpec("clq_kp", 25.0, 460.0, True, "Q10.14"),
    ParamSpec("clq_ki", 600.0, 68000.0, True, "1/s"),
    ParamSpec("ftr_kp", 25.0, 475.0, True, "Q10.14"),
    ParamSpec("ftr_ki", 600.0, 85000.0, True, "1/s"),
    ParamSpec("clq_decouple_k", -0.06, 0.06, False, "Q2.22"),
)

# Conservative detuned initial gains (sluggish ~6 Hz loop bandwidth, zero cross-decoupling)
CVG_UNTUNED_DEFAULT: dict[str, float] = {
    "agc_kp": 35.0,
    "agc_ki": 800.0,
    "clq_kp": 38.0,
    "clq_ki": 900.0,
    "ftr_kp": 42.0,
    "ftr_ki": 950.0,
    "clq_decouple_k": 0.0,
}

# Hand-tuned factory reference preset from program_triad_base_single_pass()
CVG_FACTORY_PRESET: dict[str, float] = {
    "agc_kp": 160.0,
    "agc_ki": 5000.0,
    "clq_kp": 240.0,
    "clq_ki": 12000.0,
    "ftr_kp": 240.0,
    "ftr_ki": 12000.0,
    "clq_decouple_k": 0.0,
}

R5F_ESKF_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("sig_a_nom", 0.004, 0.40, True, "m/s^2"),
    ParamSpec("sig_g_nom", 5e-5, 0.030, True, "rad/s"),
    ParamSpec("sig_bg_rw", 2e-7, 8e-4, True, "rad/s/sqrt(s)"),
    ParamSpec("bg0_std", 2e-6, 0.020, True, "rad/s"),
)

# Mismatched / overconfident initial prior: tiny bg0_std refuses to learn pre-blackout gyro bias,
# while inflated sig_g_nom causes blackout covariance blowup & GNSS reacquisition gimbal shock.
R5F_UNTUNED_DEFAULT: dict[str, float] = {
    "sig_a_nom": 0.22,
    "sig_g_nom": 0.018,
    "sig_bg_rw": 4.0e-4,
    "bg0_std": 4.0e-6,
}

R5F_HAND_PRESET: dict[str, float] = {
    "sig_a_nom": 0.05,
    "sig_g_nom": 0.005,
    "sig_bg_rw": 1.0e-5,
    "bg0_std": 0.01,
}


def params_to_unit(theta: dict[str, float], specs: tuple[ParamSpec, ...]) -> np.ndarray:
    u = np.zeros(len(specs), dtype=np.float64)
    for i, sp in enumerate(specs):
        val = float(np.clip(theta[sp.name], sp.low, sp.high))
        if sp.log_scale:
            u[i] = (math.log(val) - math.log(sp.low)) / (math.log(sp.high) - math.log(sp.low))
        else:
            u[i] = (val - sp.low) / (sp.high - sp.low)
    return np.clip(u, 0.0, 1.0)


def unit_to_params(u: np.ndarray, specs: tuple[ParamSpec, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    u_clamped = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    for i, sp in enumerate(specs):
        ui = float(u_clamped[i])
        if sp.log_scale:
            val = math.exp(math.log(sp.low) + ui * (math.log(sp.high) - math.log(sp.low)))
        else:
            val = sp.low + ui * (sp.high - sp.low)
        out[sp.name] = float(val)
    return out


# ============================================================================
# 2. Pure-NumPy Rank-mu CMA-ES & Matern-5/2 GP-UCB Bayesian Optimizers
# ============================================================================


class RankMuCMAES:
    """Hansen rank-mu + rank-1 CMA-ES on bounded unit hypercube [0, 1]^d."""

    def __init__(
        self,
        dim: int,
        u0: np.ndarray,
        sigma0: float = 0.22,
        pop_size: int | None = None,
        seed: int = 20261220,
    ) -> None:
        self.dim = int(dim)
        self.mean = np.clip(np.asarray(u0, dtype=np.float64).copy(), 0.02, 0.98)
        self.sigma = float(sigma0)
        self.lam = int(pop_size) if pop_size is not None else (4 + int(3 * math.log(self.dim)))
        self.mu = max(1, self.lam // 2)
        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mueff = float(1.0 / np.sum(self.weights**2))

        d = float(self.dim)
        self.cc = (4.0 + self.mueff / d) / (d + 4.0 + 2.0 * self.mueff / d)
        self.cs = (self.mueff + 2.0) / (d + self.mueff + 5.0)
        self.c1 = 2.0 / ((d + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((d + 2.0) ** 2 + self.mueff),
        )
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (d + 1.0)) - 1.0) + self.cs
        self.chi_n = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))

        self.pc = np.zeros(self.dim, dtype=np.float64)
        self.ps = np.zeros(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.B = np.eye(self.dim, dtype=np.float64)
        self.D = np.ones(self.dim, dtype=np.float64)
        self.gen = 0
        self.rng = np.random.default_rng(seed)
        self._last_raw: np.ndarray | None = None

    @staticmethod
    def _reflect_unit(x: np.ndarray) -> np.ndarray:
        """Reflect out-of-bounds samples smoothly back into [0, 1]^d."""
        y = np.mod(x, 2.0)
        y = np.where(y > 1.0, 2.0 - y, y)
        return np.clip(y, 0.0, 1.0)

    def ask(self) -> np.ndarray:
        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.clip(eigvals, 1e-8, 1e4)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        z = self.rng.standard_normal((self.lam, self.dim))
        steps = (z * self.D[None, :]) @ self.B.T
        raw = self.mean[None, :] + self.sigma * steps
        self._last_raw = raw
        return self._reflect_unit(raw)

    def tell(self, candidates_u: np.ndarray, costs: np.ndarray) -> None:
        order = np.argsort(np.asarray(costs, dtype=np.float64))
        raw = self._last_raw if self._last_raw is not None else candidates_u
        sel = raw[order[: self.mu]]
        old_mean = self.mean.copy()
        self.mean = np.clip(np.sum(self.weights[:, None] * sel, axis=0), 0.0, 1.0)

        inv_sqrt_C = self.B @ np.diag(1.0 / np.maximum(self.D, 1e-8)) @ self.B.T
        y_w = (self.mean - old_mean) / max(self.sigma, 1e-9)

        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (inv_sqrt_C @ y_w)
        ps_norm = float(np.linalg.norm(self.ps))
        self.gen += 1
        hsig = 1.0 if (
            ps_norm / math.sqrt(max(1.0 - (1.0 - self.cs) ** (2 * self.gen), 1e-12))
            < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
        ) else 0.0

        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        artmp = (sel - old_mean[None, :]) / max(self.sigma, 1e-9)
        rank_mu = artmp.T @ (self.weights[:, None] * artmp)
        c1a = self.c1 * (1.0 - (1.0 - hsig * hsig) * self.cc * (2.0 - self.cc))
        self.C = (1.0 - c1a - self.cmu) * self.C + self.c1 * np.outer(self.pc, self.pc) + self.cmu * rank_mu
        self.C = 0.5 * (self.C + self.C.T)

        self.sigma *= math.exp(min(1.0, (self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)))
        self.sigma = float(np.clip(self.sigma, 0.015, 0.45))


class MaternGPUCB:
    """Bayesian Optimization on [0, 1]^d using a Matern-5/2 GP & Kriging-Believer LCB batch."""

    def __init__(
        self,
        dim: int,
        u0: np.ndarray,
        batch_size: int = 2,
        n_init_batches: int = 2,
        kappa: float = 1.9,
        seed: int = 20261221,
    ) -> None:
        self.dim = int(dim)
        self.u0 = np.clip(np.asarray(u0, dtype=np.float64).copy(), 0.0, 1.0)
        self.batch_size = int(batch_size)
        self.n_init = max(4, int(n_init_batches) * self.batch_size)
        self.kappa = float(kappa)
        self.rng = np.random.default_rng(seed)
        self.X_obs: list[np.ndarray] = []
        self.y_obs: list[float] = []
        self._lhs_pool = self._build_lhs(self.n_init)
        self._lhs_cursor = 0
        self.round_idx = 0
        self.last_ask_phase = "lhs_init"

    def _build_lhs(self, n: int) -> np.ndarray:
        """Stratified Latin-Hypercube design (distinct from u0, which is evaluated at step 0)."""
        pts = np.zeros((n, self.dim), dtype=np.float64)
        for j in range(self.dim):
            perm = self.rng.permutation(n)
            pts[:, j] = (perm + self.rng.uniform(0.15, 0.85, size=n)) / float(n)
        return pts

    @staticmethod
    def _matern52_kernel(XA: np.ndarray, XB: np.ndarray, lengthscale: float) -> np.ndarray:
        diff = (XA[:, None, :] - XB[None, :, :]) / max(lengthscale, 1e-3)
        r = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-18)
        s5r = math.sqrt(5.0) * r
        return (1.0 + s5r + (5.0 / 3.0) * (r * r)) * np.exp(-s5r)

    def _fit_gp(self, X: np.ndarray, y_norm: np.ndarray) -> tuple[float, float, tuple[np.ndarray, bool], np.ndarray]:
        """Select Matern-5/2 lengthscale & noise nugget maximizing exact GP marginal likelihood."""
        best_ll = -1e30
        best_pack: tuple[float, float, tuple[np.ndarray, bool], np.ndarray] | None = None
        n = len(X)
        eye = np.eye(n, dtype=np.float64)
        for ell in (0.16, 0.28, 0.45, 0.72, 1.15):
            K0 = self._matern52_kernel(X, X, ell)
            for noise in (1e-4, 2e-3, 1.5e-2):
                K = K0 + noise * eye
                try:
                    cf = cho_factor(K, lower=True, check_finite=False)
                    alpha = cho_solve(cf, y_norm, check_finite=False)
                    logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
                    ll = -0.5 * float(y_norm @ alpha) - 0.5 * logdet
                    if ll > best_ll:
                        best_ll = ll
                        best_pack = (ell, noise, cf, alpha)
                except Exception:
                    continue
        assert best_pack is not None
        return best_pack

    def ask(self) -> np.ndarray:
        self.round_idx += 1
        if self._lhs_cursor < len(self._lhs_pool):
            end = min(len(self._lhs_pool), self._lhs_cursor + self.batch_size)
            chunk = self._lhs_pool[self._lhs_cursor : end]
            self._lhs_cursor = end
            if len(chunk) == self.batch_size:
                self.last_ask_phase = "lhs_init"
                return chunk.copy()
        self.last_ask_phase = "gp_lcb"

        X_cur = np.array(self.X_obs, dtype=np.float64)
        y_raw = np.array(self.y_obs, dtype=np.float64)
        # Rank-aware robust target warping so catastrophic spikes don't flatten GP resolution near optimum
        med = float(np.median(y_raw))
        iqr = max(float(np.percentile(y_raw, 75) - np.percentile(y_raw, 25)), 1e-4)
        y_clip = np.minimum(y_raw, med + 4.0 * iqr)
        y_mean = float(np.mean(y_clip))
        y_std = max(float(np.std(y_clip)), 1e-6)
        y_norm = (y_clip - y_mean) / y_std

        best_idx = int(np.argmin(y_raw))
        u_best = X_cur[best_idx]

        selected: list[np.ndarray] = []
        X_work = X_cur.copy()
        y_work = y_norm.copy()
        kappa_t = self.kappa * math.sqrt(1.0 + 0.25 * math.log(max(1, self.round_idx)))

        for b_idx in range(self.batch_size):
            ell, noise, cf, alpha = self._fit_gp(X_work, y_work)
            # Combine global uniform exploration + local trust-region candidates around incumbent best
            c_global = self.rng.uniform(0.0, 1.0, size=(1400, self.dim))
            tr_rad = max(0.04, 0.22 * (0.88**self.round_idx))
            c_local = np.clip(u_best[None, :] + self.rng.normal(0.0, tr_rad, size=(700, self.dim)), 0.0, 1.0)
            cands = np.vstack([c_global, c_local])

            K_s = self._matern52_kernel(cands, X_work, ell)
            mu = K_s @ alpha
            v = cho_solve(cf, K_s.T, check_finite=False)
            var = np.maximum(1.0 + noise - np.sum(K_s.T * v, axis=0), 1e-9)
            std = np.sqrt(var)

            # Vary exploration weight slightly across batch members + enforce min distance from existing points
            kap = kappa_t * (0.55 + 0.45 * b_idx)
            lcb = mu - kap * std
            dists = np.min(np.linalg.norm(cands[:, None, :] - X_work[None, :, :], axis=-1), axis=1)
            lcb = np.where(dists < 0.015, lcb + 10.0, lcb)

            pick = cands[int(np.argmin(lcb))]
            selected.append(pick)
            # Kriging-Believer hallucination updates covariance so next batch point diversifies spatially
            pred_mu = float(mu[int(np.argmin(lcb))])
            X_work = np.vstack([X_work, pick[None, :]])
            y_work = np.append(y_work, pred_mu)

        return np.array(selected, dtype=np.float64)

    def tell(self, candidates_u: np.ndarray, costs: np.ndarray) -> None:
        for u_i, c_i in zip(candidates_u, costs):
            self.X_obs.append(np.asarray(u_i, dtype=np.float64).copy())
            self.y_obs.append(float(c_i))


# ============================================================================
# 3. Host C99 Bare-Metal Firmware Mirror (Used ONLY when --mock is enabled)
# ============================================================================


class C99R5FMockRunner:
    """Compiles the exact bare-metal Cortex-R5F C99 firmware (`imu_nav_runner.c`) for offline CI."""

    _HARNESS_SRC = r"""
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "imu_nav_mailbox.h"
#include "imu_nav_runner.h"

static imu_nav_runner_t g_runner;
static imu_nav_cmd_t g_cmd_slot;
static imu_nav_mailbox_t g_mb_slot;
static imu_nav_batch_t g_ring;
static uint32_t g_fake_us = 1000U;
static int g_inited = 0;

static uint32_t mock_now_us(void) {
    g_fake_us += 22U;
    return g_fake_us;
}

int mock_service_cmds(
    const uint8_t *cmds_blob,
    uint32_t n_cmds,
    uint8_t *outs_blob,
    int last_only
) {
    if (!g_inited) {
        imu_nav_runner_init(&g_runner, (uintptr_t)&g_cmd_slot, (uintptr_t)&g_mb_slot,
                            0U, false, 200000000.0, mock_now_us, NULL, NULL);
        g_inited = 1;
    }
    uint32_t off = 0U;
    uint32_t req = 1U;
    while (off < n_cmds) {
        uint32_t chunk = n_cmds - off;
        if (chunk > IMU_NAV_BATCH_MAX_CMDS) chunk = IMU_NAV_BATCH_MAX_CMDS;
        memcpy(&g_ring.cmds[0], cmds_blob + off * sizeof(imu_nav_cmd_t), chunk * sizeof(imu_nav_cmd_t));
        g_ring.magic = IMU_NAV_BATCH_MAGIC;
        g_ring.count = chunk;
        g_ring.flags = 0U;
        g_ring.req_seq = req++;
        uint32_t done = imu_nav_runner_service_batch(&g_runner, (uintptr_t)&g_ring, 0, 0, 0U, 0U, 0U, true, false);
        if (done != chunk) return -1;
        if (!last_only) {
            memcpy(outs_blob + off * sizeof(imu_nav_mailbox_t), &g_ring.outs[0], chunk * sizeof(imu_nav_mailbox_t));
        } else if (off + chunk >= n_cmds) {
            memcpy(outs_blob, &g_ring.outs[chunk - 1U], sizeof(imu_nav_mailbox_t));
        }
        off += chunk;
    }
    return 0;
}
"""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="r5f_c99_mock_")
        td = Path(self._tmpdir.name)
        c_path = td / "mock_r5f_harness.c"
        so_path = td / "libmock_r5f.so"
        c_path.write_text(self._HARNESS_SRC, encoding="utf-8")
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-shared",
                "-fPIC",
                f"-I{REPO_ROOT / 'sw' / 'common'}",
                f"-I{REPO_ROOT / 'sw' / 'r5f_realtime' / 'src'}",
                str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "so3_eskf.c"),
                str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "ai_imu_cnn.c"),
                str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "r5f_gnc_flight_computer.c"),
                str(REPO_ROOT / "sw" / "r5f_realtime" / "src" / "imu_nav_runner.c"),
                str(c_path),
                "-lm",
                "-o",
                str(so_path),
            ],
            check=True,
        )
        self._lib = ctypes.CDLL(str(so_path))
        self._lib.mock_service_cmds.restype = ctypes.c_int
        self._lib.mock_service_cmds.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_int,
        ]

    def batch_imu_steps(
        self,
        cmds: list[ImuNavCmd],
        *,
        last_only: bool = False,
        sample_each_batch: bool = False,
        ring_batch_size: int = 27,
    ) -> list[ImuNavMailbox]:
        n = len(cmds)
        in_blob = b"".join(pack_imu_nav_cmd(c) for c in cmds)
        out_cnt = 1 if last_only else n
        out_buf = ctypes.create_string_buffer(out_cnt * IMU_NAV_MAILBOX_BYTES)
        rc = self._lib.mock_service_cmds(in_blob, n, out_buf, 1 if last_only else 0)
        if rc != 0:
            raise RuntimeError(f"C99R5FMockRunner returned rc={rc}")
        raw = out_buf.raw
        all_mbs = [
            parse_imu_nav_mailbox(raw[i * IMU_NAV_MAILBOX_BYTES : (i + 1) * IMU_NAV_MAILBOX_BYTES], strict=True)
            for i in range(out_cnt)
        ]
        if sample_each_batch and not last_only:
            step_m = max(1, int(ring_batch_size))
            sampled: list[ImuNavMailbox] = []
            idx = 0
            while idx < len(all_mbs):
                take = min(11 if (cmds[idx].flags & IMU_CMD_FLAG_RESET) else step_m, len(all_mbs) - idx)
                sampled.append(all_mbs[idx + take - 1])
                idx += take
            return sampled
        return all_mbs


# ============================================================================
# 4. Stage A: PL CVG Fixed-Point Closed-Loop PI & Decoupling Evaluator
# ============================================================================


def build_cvg_tuning_stimulus(fs_out_hz: float = 400.0) -> tuple[np.ndarray, np.ndarray]:
    """Build 1.60 s (640-frame @ 400 Hz) 3-axis step + bipolar multi-tone chirp stimulus."""
    n = int(round(1.60 * fs_out_hz))
    t = np.arange(n, dtype=np.float64) / fs_out_hz
    w_true = np.zeros((n, 3), dtype=np.float64)

    i_step0 = int(round(0.25 * fs_out_hz))
    i_chirp0 = int(round(0.75 * fs_out_hz))
    i_zero1 = int(round(1.25 * fs_out_hz))

    # Segment 1 (0.25..0.75 s): crisp 3-axis step (+120, -80, +40 dps)
    w_true[i_step0:i_chirp0, 0] = 120.0
    w_true[i_step0:i_chirp0, 1] = -80.0
    w_true[i_step0:i_chirp0, 2] = 40.0

    # Segment 2 (0.75..1.25 s): bipolar reversal + 12/16/20 Hz dynamic multi-tone excitation
    tc = t[i_chirp0:i_zero1] - t[i_chirp0]
    win = np.sin(math.pi * tc / max(float(tc[-1]), 1e-6)) ** 2
    w_true[i_chirp0:i_zero1, 0] = -90.0 + 35.0 * win * np.sin(2.0 * math.pi * 12.0 * tc)
    w_true[i_chirp0:i_zero1, 1] = 60.0 + 25.0 * win * np.sin(2.0 * math.pi * 16.0 * tc)
    w_true[i_chirp0:i_zero1, 2] = -30.0 + 18.0 * win * np.sin(2.0 * math.pi * 20.0 * tc)

    return t, w_true


class SiliconCVGEvaluator:
    """Evaluates 7-parameter fixed-point CVG PI + decoupling candidates on live XCZU1CG PL (or mock)."""

    def __init__(
        self,
        client: ZUBoardClient | None,
        *,
        fs_hil_hz: float = 125_000.0,
        fs_out_hz: float = 400.0,
        split_hz: float = 2.0,
    ) -> None:
        self.client = client
        self.p = PRESETS["drg_11khz_q100k"]
        self.fs_out_hz = float(fs_out_hz)
        self.decim = max(1, int(round(fs_hil_hz / self.fs_out_hz)))
        # Match actual hardware frame rate fs_hil_hz / decim exactly
        self.fs_hil_hz = float(self.decim) * self.fs_out_hz
        self.lpf_shift = default_lpf_shift_for_fs(self.fs_hil_hz)
        self.boxcar_log2 = min(8, int(math.floor(math.log2(max(self.decim, 1)))))
        self.split_hz = float(split_hz)
        self.t_s, self.w_true_dps = build_cvg_tuning_stimulus(self.fs_out_hz)

        if self.client is not None:
            ftrt_tier, auto_div, pl_clk_hz = detect_ftrt_tier(self.client)
            self.tier2 = ftrt_tier >= 2
            self.turbo_div = auto_div
            self.pl_clk_hz = pl_clk_hz
        else:
            self.tier2 = True
            self.turbo_div = 14
            self.pl_clk_hz = 270_000_000.0

        cor_scale = 0.5 * (2.0 * self.p.angular_gain * DEG2RAD) / self.fs_hil_hz * float(1 << SMALL_COEFF_FRAC)
        self.tx_all = np.round(self.w_true_dps * cor_scale).astype(np.int64).astype(np.int32).astype("<u4")
        self._base_initialized = False

    def _program_static_plant_once(self) -> None:
        assert self.client is not None
        dt = 1.0 / self.fs_hil_hz
        w0 = self.p.w0
        wy = 2.0 * math.pi * (self.p.f0_hz + self.split_hz)
        k_xy = 2.0 * self.p.angular_gain * (self.p.quad_equiv_dps * DEG2RAD)
        pll_scale = (2**40 / (2.0 * math.pi * self.fs_hil_hz)) / (2**22)
        decim_reg = (
            ((int(self.turbo_div) & 0xFF) << 24)
            | ((int(self.boxcar_log2) & 0xF) << 20)
            | ((int(self.lpf_shift) & 0xF) << 16)
            | (int(self.decim) & 0xFFFF)
        )
        tcn_sh = tcn_fs_shift_for_fs(self.fs_hil_hz) if self.tier2 else None
        tcn_bits = ((tcn_sh & 0x3) << 19) if tcn_sh is not None else 0
        self.ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | CTRL_NOTCH_2F0 | tcn_bits
        # Set hardware DX_SETPOINT = 0.95 FS (matching cost target 0.95) and preload vx = 0.935 FS
        # so every evaluation exercises a genuine 1.5% AGC lock transient toward 0.950 FS!
        dx_sp_q22 = int(round(0.95 * (1 << 22)))
        vx_q44 = int(round(0.935 * (1 << 44)))
        rrw_notch = pack_rrw_notch_reg(0, self.fs_hil_hz, self.p.f0_hz, tier2=self.tier2)

        pairs: list[tuple[int, int]] = [
            (0x00, CTRL_AXIS_BCAST | CTRL_SOFT_RST),
            (0x00, CTRL_AXIS_BCAST | self.ctrl_en),
            (0x04, decim_reg),
            (0x08, 16),
            (0x0C, int(round((self.p.f0_hz / self.fs_hil_hz) * (2**32))) & 0xFFFFFFFF),
            (0x10, dx_sp_q22),
            (0x14, 0),
            (0x1C, _to_s24(800.0 * pll_scale, 14)),
            (0x20, _to_s24(200_000.0 * dt * pll_scale, 14)),
            (0x3C, 0),
            (0x40, int(round((w0 / self.p.q_x) * (1 << 22))) & 0xFFFFFFFF),
            (0x44, 0),
            (0x48, 0),
            (0x4C, vx_q44 & 0xFFFFFFFF),
            (0x50, (vx_q44 >> 32) & 0xFFFF),
            (REG_NOISE_AMP, (12 << 16) | 30),
            (REG_RRW_STEP, rrw_notch),
            (REG_SY_SETPOINT, 0),
            (REG_SLEW_SX_THRESH, 65000),  # Keep both FTR & CLQ loops continuously active during tuning
            (REG_DRIVE_PHI_BASE, (-1) & 0xFFFFFF),
            (REG_DRIVE_PHI_FREQCO, 0),
        ]
        for addr_lo, val, frac in [
            (0x54, math.cos(w0 * dt), 34),
            (0x5C, math.sin(w0 * dt), 34),
            (0x64, math.cos(wy * dt), 34),
            (0x6C, math.sin(wy * dt), 34),
            (0x74, 0.5 * (w0 / self.p.q_x) * dt, SMALL_COEFF_FRAC),
            (0x7C, 0.5 * (wy / self.p.q_y) * dt, SMALL_COEFF_FRAC),
            (0x84, 0.5 * k_xy * dt, SMALL_COEFF_FRAC),
            (0x8C, 0.0, SMALL_COEFF_FRAC),
            (0x94, 0.0, SMALL_COEFF_FRAC),
            (0x9C, 0.5 * dt, 36),
        ]:
            lo, hi = _to_s36(val, frac)
            pairs.append((addr_lo, lo))
            pairs.append((addr_lo + 4, hi))

        for ax in range(3):
            pairs.append((0x00, (ax << CTRL_AXIS_SEL_SHIFT) | self.ctrl_en))
            pairs.append((REG_NOISE_SEED, 0x5A17_1000 + ax * 0x1337))
        self.client.reg_batch_write(pairs)
        self._base_initialized = True

    def _eval_mock_model(self, theta: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Calibrated discrete-time 3-stage Erlang lock-in LPF + Q10.14 PI model for offline CI."""
        n = len(self.t_s)
        sub = 8  # 3.2 kHz envelope integration captures Erlang-3 LPF phase lag & PI ringing
        dt = 1.0 / (self.fs_out_hz * sub)
        dt_hil = 1.0 / self.fs_hil_hz
        tau_lpf = float(1 << self.lpf_shift) / self.fs_hil_hz
        alpha_lpf = 1.0 - math.exp(-dt / max(tau_lpf, 1e-9))

        # Exact Q10.14 hardware quantization of gains
        q14 = float(1 << 14)
        kp_agc = round(min(511.9, theta["agc_kp"]) * q14) / q14
        ki_agc = (round(min(511.9, theta["agc_ki"] * dt_hil) * q14) / q14) / dt_hil
        kp_clq = round(min(511.9, theta["clq_kp"]) * q14) / q14
        ki_clq = (round(min(511.9, theta["clq_ki"] * dt_hil) * q14) / q14) / dt_hil
        kp_ftr = round(min(511.9, theta["ftr_kp"]) * q14) / q14
        ki_ftr = (round(min(511.9, theta["ftr_ki"] * dt_hil) * q14) / q14) / dt_hil
        k_dec = round(theta["clq_decouple_k"] * float(1 << 22)) / float(1 << 22)

        ag = self.p.angular_gain
        gamma_x = self.p.w0 / self.p.q_x
        gamma_y = self.p.w0 / self.p.q_y
        dw_split = 2.0 * math.pi * self.split_hz
        k_xy = 2.0 * ag * (self.p.quad_equiv_dps * DEG2RAD)

        w_ftr_out = np.zeros((n, 3), dtype=np.float64)
        sx_out = np.zeros((n, 3), dtype=np.float64)
        sy_out = np.zeros((n, 3), dtype=np.float64)
        amp_out = np.zeros((n, 3), dtype=np.float64)

        rng = np.random.default_rng(20260401)
        # Vectorize over all 3 axes simultaneously for 3x faster offline --mock CI
        amp = np.full(3, 0.942, dtype=np.float64)
        agc_int = np.full(3, gamma_x * 0.95, dtype=np.float64)
        sx = np.zeros(3, dtype=np.float64)
        sy = np.zeros(3, dtype=np.float64)
        sx1 = np.zeros(3, dtype=np.float64)
        sx2 = np.zeros(3, dtype=np.float64)
        sx3 = np.zeros(3, dtype=np.float64)
        sy1 = np.zeros(3, dtype=np.float64)
        sy2 = np.zeros(3, dtype=np.float64)
        sy3 = np.zeros(3, dtype=np.float64)
        amp1 = np.full(3, 0.95, dtype=np.float64)
        amp2 = np.full(3, 0.95, dtype=np.float64)
        amp3 = np.full(3, 0.95, dtype=np.float64)
        ftr_int = np.zeros(3, dtype=np.float64)
        clq_int = np.full(3, -k_xy, dtype=np.float64)

        for _ in range(int(round(0.025 / dt))):
            amp1 += alpha_lpf * (amp - amp1)
            amp2 += alpha_lpf * (amp1 - amp2)
            amp3 += alpha_lpf * (amp2 - amp3)
            e_a = 0.95 - amp3
            agc_int = np.clip(agc_int + ki_agc * e_a * dt, -2.0, 2.0)
            u_agc = np.clip(kp_agc * e_a + agc_int, -2.0, 2.0)
            amp = np.clip(amp + 0.5 * (u_agc - gamma_x * amp) * dt, 0.05, 1.95)

        noise_mat = rng.normal(0.0, 2.0e-5, size=(n, sub, 3))
        w_rad_all = self.w_true_dps * DEG2RAD
        for i in range(n):
            w_rad = w_rad_all[i]
            u_ftr_acc = np.zeros(3, dtype=np.float64)
            sx_acc = np.zeros(3, dtype=np.float64)
            sy_acc = np.zeros(3, dtype=np.float64)
            amp_acc = np.zeros(3, dtype=np.float64)
            for s_i in range(sub):
                sx1 += alpha_lpf * (sx - sx1)
                sx2 += alpha_lpf * (sx1 - sx2)
                sx3 += alpha_lpf * (sx2 - sx3)
                sy1 += alpha_lpf * (sy - sy1)
                sy2 += alpha_lpf * (sy1 - sy2)
                sy3 += alpha_lpf * (sy2 - sy3)
                amp1 += alpha_lpf * (amp - amp1)
                amp2 += alpha_lpf * (amp1 - amp2)
                amp3 += alpha_lpf * (amp2 - amp3)

                e_a = 0.95 - amp3
                agc_int = np.clip(agc_int + ki_agc * e_a * dt, -2.0, 2.0)
                u_agc = np.clip(kp_agc * e_a + agc_int, -2.0, 2.0)
                amp = np.clip(amp + 0.5 * (u_agc - gamma_x * amp) * dt, 0.05, 1.95)

                ftr_int = np.clip(ftr_int + ki_ftr * sx3 * dt, -3.5, 3.5)
                u_ftr = np.clip(kp_ftr * sx3 + ftr_int, -3.8, 3.8)

                e_sy = -sy3
                clq_int = np.clip(clq_int + ki_clq * e_sy * dt, -3.5, 3.5)
                u_clq = np.clip(kp_clq * e_sy + clq_int + k_dec * u_ftr, -3.8, 3.8)

                dsx = 0.5 * (2.0 * ag * amp * w_rad - u_ftr - gamma_y * sx + 2.0 * dw_split * sy) + noise_mat[i, s_i]
                dsy = 0.5 * (k_xy * amp + u_clq + 0.018 * u_ftr - gamma_y * sy - 2.0 * dw_split * sx)
                sx = np.clip(sx + dsx * dt, -1.95, 1.95)
                sy = np.clip(sy + dsy * dt, -1.95, 1.95)

                u_ftr_acc += u_ftr
                sx_acc += sx3
                sy_acc += sy3
                amp_acc += amp3

            u_avg = u_ftr_acc / sub
            amp_avg = np.maximum(amp_acc / sub, 1e-3)
            w_ftr_out[i] = (u_avg / (2.0 * ag * amp_avg)) / DEG2RAD
            sx_out[i] = sx_acc / sub
            sy_out[i] = sy_acc / sub
            amp_out[i] = amp_avg

        return w_ftr_out, sx_out, sy_out, amp_out

    def evaluate(self, theta: dict[str, float], return_traces: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.client is None:
            w_ftr, sx, sy, amp = self._eval_mock_model(theta)
        else:
            if not self._base_initialized:
                self._program_static_plant_once()
            dt = 1.0 / self.fs_hil_hz
            k_dec_s24 = int(round(float(theta["clq_decouple_k"]) * (1 << 22))) & 0xFFFFFF
            ctrl_base = CTRL_TRIAD_EN | CTRL_RUN | self.ctrl_en
            ctrl_stream = ctrl_base | CTRL_STREAM_RATE
            gain_pairs = [
                (0x00, CTRL_AXIS_BCAST | self.ctrl_en),
                (0x24, _to_s24(float(theta["agc_kp"]), 14)),
                (0x28, _to_s24(float(theta["agc_ki"]) * dt, 14)),
                (0x2C, _to_s24(float(theta["clq_kp"]), 14)),
                (0x30, _to_s24(float(theta["clq_ki"]) * dt, 14)),
                (0x34, _to_s24(float(theta["ftr_kp"]), 14)),
                (0x38, _to_s24(float(theta["ftr_ki"]) * dt, 14)),
                (REG_CLQ_DECOUPLE_K, k_dec_s24),
                (0x00, CTRL_AXIS_BCAST | self.ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD),
                (0x00, ctrl_stream),
            ]
            self.client.reg_batch_write(gain_pairs)
            # Settle 48 frames (0.12 s gyro time = ~0.8 ms FPGA compute) & flush FIFO in one MM2S+S2MM stream
            warm_n = 48
            _ = self.client.dma_stream(np.tile(self.tx_all[0], warm_n), warm_n * 24)
            n_frames = len(self.t_s)
            rx = self.client.dma_stream(self.tx_all.ravel(), n_frames * 24).reshape(n_frames, 3, 8)

            w_ftr = np.zeros((n_frames, 3), dtype=np.float64)
            sx = np.zeros((n_frames, 3), dtype=np.float64)
            sy = np.zeros((n_frames, 3), dtype=np.float64)
            amp = np.zeros((n_frames, 3), dtype=np.float64)
            for ax in range(3):
                dec = decode_hw_frames(
                    rx[:, ax, :],
                    self.p,
                    decim_hz=self.fs_out_hz,
                    omega_true=self.w_true_dps[:, ax],
                    lpf_shift=self.lpf_shift,
                    boxcar_log2=self.boxcar_log2,
                    fs_hil_hz=self.fs_hil_hz,
                )
                w_ftr[:, ax] = dec.omega_ftr_dps
                dx = rx[:, ax, 0].astype(np.float64) / float(1 << 22)
                dy = rx[:, ax, 1].astype(np.float64) / float(1 << 22)
                sx_raw = rx[:, ax, 2].astype(np.float64) / float(1 << 22)
                sy_raw = rx[:, ax, 3].astype(np.float64) / float(1 << 22)
                am = np.maximum(np.hypot(dx, dy), 1e-3)
                sx[:, ax] = (sx_raw * dx - sy_raw * dy) / am
                sy[:, ax] = (sx_raw * dy + sy_raw * dx) / am
                amp[:, ax] = am

        wall_ms = (time.perf_counter() - t0) * 1000.0

        # Physical closed-loop metrics across the 3 axes
        err = w_ftr - self.w_true_dps
        rmse_all_dps = float(np.sqrt(np.mean(err**2)))
        # Settled step plateau (0.40..0.73 s = indices 160..292)
        plateau_err = w_ftr[160:292, :] - self.w_true_dps[160:292, :]
        sf_ppms = [
            abs(float(np.mean(w_ftr[180:292, 0]) - 120.0) / 120.0) * 1e6,
            abs(float(np.mean(w_ftr[180:292, 1]) - (-80.0)) / 80.0) * 1e6,
            abs(float(np.mean(w_ftr[180:292, 2]) - 40.0) / 40.0) * 1e6,
        ]
        max_sf_ppm = float(max(sf_ppms))

        # Step overshoot (%) on X (+120 dps), Y (-80 dps), Z (+40 dps) over 0.25..0.73 s (100..292)
        os_x = max(0.0, (float(np.max(w_ftr[100:292, 0])) - 120.0) / 120.0 * 100.0)
        os_y = max(0.0, (float(np.max(-w_ftr[100:292, 1])) - 80.0) / 80.0 * 100.0)
        os_z = max(0.0, (float(np.max(w_ftr[100:292, 2])) - 40.0) / 40.0 * 100.0)
        max_overshoot_pct = float(max(os_x, os_y, os_z))

        # High-frequency ringing / limit-cycle chatter on steady-state plateaus (indices 30..95, 175..292, 550..635)
        ring_diff = np.vstack([
            np.diff(plateau_err, axis=0),
            np.diff(w_ftr[30:95, :], axis=0),
            np.diff(w_ftr[550:635, :], axis=0),
        ])
        ring_rms_dps = float(np.sqrt(np.mean(ring_diff**2)))

        # Dynamic chirp tracking RMSE (0.78..1.23 s = indices 312..492)
        chirp_rmse_dps = float(np.sqrt(np.mean((w_ftr[312:492, :] - self.w_true_dps[312:492, :]) ** 2)))

        # Residual Coriolis deflection SX, quadrature leakage SY, and AGC amplitude error (milli-FS)
        sx_mfs = float(np.sqrt(np.mean(sx**2)) * 1e3)
        sy_mfs = float(np.sqrt(np.mean(sy**2)) * 1e3)
        agc_err_mfs = float(np.sqrt(np.mean((amp - 0.95) ** 2)) * 1e3)

        # Instability / saturation barrier
        sat_pen = 0.0
        if float(np.max(np.abs(amp - 0.95))) > 0.15 or float(np.max(np.abs(w_ftr))) > 450.0:
            sat_pen = 250.0

        cost = (
            1.00 * rmse_all_dps
            + 1.35 * chirp_rmse_dps
            + 0.45 * max(0.0, max_overshoot_pct - 2.5)
            + 3.20 * ring_rms_dps
            + 0.012 * max_sf_ppm
            + 1.80 * sx_mfs
            + 6.50 * sy_mfs
            + 2.00 * agc_err_mfs
            + sat_pen
        )

        out: dict[str, Any] = {
            "cost": round(float(cost), 4),
            "rmse_all_dps": round(rmse_all_dps, 4),
            "chirp_rmse_dps": round(chirp_rmse_dps, 4),
            "max_overshoot_pct": round(max_overshoot_pct, 2),
            "ring_rms_dps": round(ring_rms_dps, 4),
            "max_sf_ppm": round(max_sf_ppm, 1),
            "sx_rms_mfs": round(sx_mfs, 4),
            "sy_rms_mfs": round(sy_mfs, 4),
            "agc_err_mfs": round(agc_err_mfs, 4),
            "wall_ms": round(wall_ms, 2),
        }
        if return_traces:
            out["traces"] = {
                "t_s": np.round(self.t_s, 4).tolist(),
                "w_true_x_dps": np.round(self.w_true_dps[:, 0], 3).tolist(),
                "w_ftr_x_dps": np.round(w_ftr[:, 0], 4).tolist(),
                "w_true_y_dps": np.round(self.w_true_dps[:, 1], 3).tolist(),
                "w_ftr_y_dps": np.round(w_ftr[:, 1], 4).tolist(),
                "sx_x_mfs": np.round(sx[:, 0] * 1e3, 4).tolist(),
                "sy_x_mfs": np.round(sy[:, 0] * 1e3, 4).tolist(),
            }
        return out


# ============================================================================
# 5. Stage B: Bare-Metal Cortex-R5F ESKF + GNC Blackout-to-Landing Evaluator
# ============================================================================


class SiliconR5FESKFEvaluator:
    """Evaluates 4-parameter ESKF+GNC tuning on bare-metal Cortex-R5F across 45 s 100 Hz descents."""

    def __init__(
        self,
        client: ZUBoardClient | None,
        *,
        n_train_seeds: int = 2,
        n_val_seeds: int = 3,
        fs_hil_hz: float = 125_000.0,
    ) -> None:
        self.client = client
        self.mock_r5f = C99R5FMockRunner() if client is None else None
        self.truth = build_booster_rtls_aero_truth(duration_s=280.0, fs_hz=100.0)
        td_idx = int(np.argmax(self.truth["pos_w"][1000:, 2] <= 0.05)) + 1000
        self.i1 = td_idx + 1
        # 4,500 dynamic 100 Hz steps (t = 234.08 s -> 279.07 s = 45.00 s):
        # includes 6.0 s pre-blackout GNSS fixes (bias observability) + 16.0 s transonic
        # ionized-plume/RF blackout (240..256 s, 5.7 km -> 1.6 km) + GNSS multipath &
        # 3,000 m RadAlt reacquisition + terminal TVC hover-slam touchdown at LZ-1!
        self.n_steps = 4500
        self.i0 = self.i1 - self.n_steps
        self.dt_s = 0.01
        self.t_bo_start = 240.0
        self.t_bo_end = 256.0

        total_seeds = int(n_train_seeds) + int(n_val_seeds)
        t_cap0 = time.perf_counter()
        self.gyro_res_dps, self.cap_meta = capture_live_silicon_gyro_residuals(
            client,
            "stage1_v4_selfcal",
            n_runs=total_seeds,
            n_steps=self.n_steps,
            fs_hz=100.0,
            fs_hil_hz=fs_hil_hz,
        )
        self.cap_wall_s = time.perf_counter() - t_cap0
        self.n_train = int(n_train_seeds)
        self.n_val = int(n_val_seeds)

        # Precompute deterministic realistic sensor realizations (turn-on thermal gyro bias +
        # vibration accel noise + GNSS plasma-sheath multipath + RadAlt noise) per seed
        self.train_cases = [self._build_case(s) for s in range(self.n_train)]
        self.val_cases = [self._build_case(self.n_train + s) for s in range(self.n_val)]
        self._step_seq = 100_000

    def _build_case(self, seed_idx: int) -> dict[str, Any]:
        rng = np.random.default_rng(20268800 + seed_idx * 131)
        # Uncalibrated turn-on / thermal hysteresis residual (~65 deg/hr = 3.15e-4 rad/s) + live PL residuals
        turnon_bg_rads = rng.normal(0.0, 65.0 * DEG2RAD / 3600.0, size=3)
        pl_res_rads = self.gyro_res_dps[seed_idx] * DEG2RAD
        w_true = self.truth["w_b"][self.i0 : self.i1]
        f_true = self.truth["f_b"][self.i0 : self.i1]
        pos_true = self.truth["pos_w"][self.i0 : self.i1]
        vel_true = self.truth["vel_w"][self.i0 : self.i1]
        t_arr = self.truth["t"][self.i0 : self.i1]

        acc_bias = rng.normal(0.0, 0.012, size=3)
        w_meas = w_true + turnon_bg_rads[None, :] + 3.0 * pl_res_rads
        f_meas = f_true + acc_bias[None, :] + rng.normal(0.0, 0.045, size=f_true.shape)

        # GNSS fixes (0.45 m nominal 1-sigma matching so3_eskf_update_gnss(0.45), 1.9 m sheath-exit multipath)
        gnss_noise = rng.normal(0.0, 0.45, size=pos_true.shape)
        sheath_mask = (t_arr > self.t_bo_end) & (t_arr <= self.t_bo_end + 3.0)
        gnss_noise[sheath_mask] *= 4.2
        gnss_meas = pos_true + gnss_noise
        radalt_meas = pos_true[:, 2] + rng.normal(0.0, 0.45, size=self.n_steps)
        raddop_meas = vel_true[:, 2] + rng.normal(0.0, 0.08, size=self.n_steps)

        # Initial uncertainty matched to so3_eskf_init P0 (p_pos=1e-4 -> 0.01 m, p_vel=1e-4 -> 0.01 m/s, p_att=1e-5)
        R0 = self.truth["R_wb"][self.i0]
        dth0 = rng.normal(0.0, 0.002, size=3)
        R0_init = R0 @ Rotation.from_rotvec(dth0).as_matrix()
        q_xyzw = Rotation.from_matrix(R0_init).as_quat()
        q_wxyz = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))

        return {
            "seed_idx": seed_idx,
            "t_arr": t_arr,
            "pos_true": pos_true,
            "vel_true": vel_true,
            "turnon_bg_rads": turnon_bg_rads,
            "w_meas": w_meas,
            "f_meas": f_meas,
            "gnss_meas": gnss_meas,
            "radalt_meas": radalt_meas,
            "raddop_meas": raddop_meas,
            "p0": pos_true[0] + rng.normal(0.0, 0.01, size=3),
            "v0": vel_true[0] + rng.normal(0.0, 0.01, size=3),
            "q_wxyz": q_wxyz,
        }

    def _run_case(self, case: dict[str, Any], theta: dict[str, float]) -> tuple[list[ImuNavMailbox], float]:
        base = self._step_seq
        self._step_seq += self.n_steps + 16
        ex_flag = IMU_NAV_FLAG_GNC_FC_EN | IMU_NAV_FLAG_GNC_EXT_NAV

        cmds: list[ImuNavCmd] = [
            ImuNavCmd(
                step_id=base,
                flags=IMU_CMD_FLAG_RESET | ex_flag,
                dt_s=self.dt_s,
                f_meas_mps2=tuple(float(v) for v in case["f_meas"][0]),
                gnss_pos_m=tuple(float(v) for v in case["p0"]),
                init_vel_mps=tuple(float(v) for v in case["v0"]),
                init_quat=case["q_wxyz"],
                sig_a_nom=float(theta["sig_a_nom"]),
                sig_g_nom=float(theta["sig_g_nom"]),
                sig_bg_rw=float(theta["sig_bg_rw"]),
                bg0_std=float(theta["bg0_std"]),
            )
        ]
        t_arr = case["t_arr"]
        pos_true = case["pos_true"]
        w_m = case["w_meas"]
        f_m = case["f_meas"]
        g_m = case["gnss_meas"]
        ra_m = case["radalt_meas"]
        rd_m = case["raddop_meas"]

        for k in range(self.n_steps):
            tk = float(t_arr[k])
            alt_true = float(pos_true[k, 2])
            in_bo = self.t_bo_start <= tk <= self.t_bo_end
            fl = ex_flag | IMU_NAV_FLAG_FLEX_NOTCH_EN
            if (not in_bo) and (k % 10 == 0):
                fl |= IMU_CMD_FLAG_GNSS_VALID
            rad_due = (not in_bo) and (alt_true <= BOOSTER_RADALT_LOCK_M) and (k % 5 == 0)
            if rad_due:
                fl |= IMU_CMD_FLAG_BARO_VALID
            cmds.append(
                ImuNavCmd(
                    step_id=base + 1 + k,
                    flags=fl,
                    dt_s=self.dt_s,
                    w_meas_rads=(float(w_m[k, 0]), float(w_m[k, 1]), float(w_m[k, 2])),
                    f_meas_mps2=(float(f_m[k, 0]), float(f_m[k, 1]), float(f_m[k, 2])),
                    gnss_pos_m=(float(g_m[k, 0]), float(g_m[k, 1]), float(g_m[k, 2])),
                    alt_baro_m=float(max(0.0, ra_m[k])),
                    reserved_cmd=(
                        0,
                        _f32_to_u32(float(rd_m[k])) if rad_due else 0,
                        _f32_to_u32(tk),
                    ),
                )
            )

        t0 = time.perf_counter()
        if self.client is not None:
            mbs = self.client.batch_imu_steps(
                cmds, flush_ai=False, last_only=False, sample_each_batch=True, ring_batch_size=27
            )
        else:
            assert self.mock_r5f is not None
            mbs = self.mock_r5f.batch_imu_steps(cmds, last_only=False, sample_each_batch=True, ring_batch_size=27)
        wall_s = time.perf_counter() - t0
        dyn_mbs = [m for m in mbs if int(m.last_step_id) >= base + 1]
        return dyn_mbs, wall_s

    def evaluate(
        self,
        theta: dict[str, float],
        *,
        use_validation: bool = False,
        return_traces: bool = False,
    ) -> dict[str, Any]:
        cases = self.val_cases if use_validation else self.train_cases
        rmse_list: list[float] = []
        bo_peak_list: list[float] = []
        td_err_list: list[float] = []
        gim_rate_list: list[float] = []
        nees_list: list[float] = []
        std_mean_list: list[float] = []
        wall_total_s = 0.0
        trace_t_ref: np.ndarray | None = None
        trace_alt_ref: np.ndarray | None = None
        trace_err_curves: list[np.ndarray] = []
        trace_sig3_curves: list[np.ndarray] = []
        trace_gim_curves: list[np.ndarray] = []

        for c_idx, case in enumerate(cases):
            steps_mb, wall_s = self._run_case(case, theta)
            wall_total_s += wall_s
            end_id = int(steps_mb[-1].last_step_id)
            k_idx = np.clip(
                np.array([self.n_steps - 1 - (end_id - int(m.last_step_id)) for m in steps_mb], dtype=np.int64),
                0,
                self.n_steps - 1,
            )
            p_est = np.array([m.pos_m for m in steps_mb], dtype=np.float64)
            p_std = np.maximum(np.array([m.pos_std_m for m in steps_mb], dtype=np.float64), 1e-3)
            gim_y_deg = np.array([math.degrees(_u32_to_f32(m.reserved_tail[4])) for m in steps_mb], dtype=np.float64)
            gim_z_deg = np.array([math.degrees(_u32_to_f32(m.reserved_tail[5])) for m in steps_mb], dtype=np.float64)

            p_true_sub = case["pos_true"][k_idx]
            t_sub = case["t_arr"][k_idx]
            err_vec = p_est - p_true_sub
            err_3d = np.linalg.norm(err_vec, axis=1)
            rmse_3d = float(np.sqrt(np.mean(err_3d**2)))
            bo_mask = (t_sub >= self.t_bo_start) & (t_sub <= self.t_bo_end + 1.0)
            bo_peak = float(np.max(err_3d[bo_mask])) if np.any(bo_mask) else rmse_3d
            td_err = float(err_3d[-1])

            # Post-blackout reacquisition + terminal TVC gimbal slew smoothness (deg/s)
            active_mask = t_sub >= self.t_bo_end
            dt_sub = np.maximum(np.diff(t_sub[active_mask]), 1e-3)
            dgim = np.hypot(np.diff(gim_y_deg[active_mask]), np.diff(gim_z_deg[active_mask])) / dt_sub
            gim_rate_rms = float(np.sqrt(np.mean(dgim**2))) if len(dgim) > 0 else 0.0

            # 3-DOF position NEES consistency after initial 1.0 s settle (chi^2_3 target = 3.0)
            nees_mask = t_sub >= (float(t_sub[0]) + 1.0)
            nees_t = np.sum((err_vec[nees_mask] / p_std[nees_mask]) ** 2, axis=1)
            mean_nees = float(np.clip(np.mean(nees_t), 0.0, 250.0))
            mean_std_3d = float(np.mean(np.linalg.norm(p_std, axis=1)))

            rmse_list.append(rmse_3d)
            bo_peak_list.append(bo_peak)
            td_err_list.append(td_err)
            gim_rate_list.append(gim_rate_rms)
            nees_list.append(mean_nees)
            std_mean_list.append(mean_std_3d)

            if return_traces:
                if trace_t_ref is None:
                    trace_t_ref = t_sub
                    trace_alt_ref = p_true_sub[:, 2]
                trace_err_curves.append(err_3d)
                trace_sig3_curves.append(3.0 * np.linalg.norm(p_std, axis=1))
                trace_gim_curves.append(gim_y_deg)

        trace_payload: dict[str, Any] = {}
        if return_traces and trace_t_ref is not None and trace_alt_ref is not None:
            mlen = min(len(c) for c in trace_err_curves)
            err_rms_curve = np.sqrt(np.mean(np.array([c[:mlen] ** 2 for c in trace_err_curves]), axis=0))
            sig3_rms_curve = np.sqrt(np.mean(np.array([c[:mlen] ** 2 for c in trace_sig3_curves]), axis=0))
            gim_seed0_curve = trace_gim_curves[0][:mlen]
            trace_payload = {
                "n_seeds_averaged": len(trace_err_curves),
                "t_s": np.round(trace_t_ref[:mlen], 2).tolist(),
                "err_3d_m": np.round(err_rms_curve, 3).tolist(),
                "sigma3_3d_m": np.round(sig3_rms_curve, 3).tolist(),
                "gimbal_y_deg": np.round(gim_seed0_curve, 3).tolist(),
                "alt_true_m": np.round(trace_alt_ref[:mlen], 2).tolist(),
            }

        rmse_m = float(np.mean(rmse_list))
        bo_peak_m = float(np.mean(bo_peak_list))
        td_m = float(np.mean(td_err_list))
        gim_dps = float(np.mean(gim_rate_list))
        nees_val = float(np.mean(nees_list))
        std_3d_m = float(np.mean(std_mean_list))

        # Log-ratio + upper-tail NEES consistency penalty keeps 1-sigma covariance calibrated near chi^2_3 = 3.0
        nees_log_pen = abs(math.log(max(nees_val, 0.05) / 3.0)) + 0.35 * max(0.0, nees_val - 4.2)
        cost = (
            1.00 * rmse_m
            + 0.35 * bo_peak_m
            + 2.40 * td_m
            + 0.45 * gim_dps
            + 2.40 * nees_log_pen
            + 0.10 * std_3d_m
        )

        out = {
            "cost": round(float(cost), 4),
            "pos_rmse_3d_m": round(rmse_m, 3),
            "blackout_peak_err_m": round(bo_peak_m, 3),
            "touchdown_err_3d_m": round(td_m, 3),
            "gimbal_rate_rms_dps": round(gim_dps, 3),
            "mean_nees_3d": round(nees_val, 3),
            "mean_pos_std_3d_m": round(std_3d_m, 3),
            "wall_s": round(wall_total_s, 3),
            "ftrt_x": round((len(cases) * self.n_steps * self.dt_s) / max(wall_total_s, 1e-6), 1),
        }
        if return_traces:
            out["traces"] = trace_payload
        return out


# ============================================================================
# 6. Unified Optimization Loop & Hardware Campaign Runner
# ============================================================================


def _run_opt_loop(
    specs: tuple[ParamSpec, ...],
    init_theta: dict[str, float],
    eval_fn: Callable[[dict[str, float]], dict[str, Any]],
    *,
    optimizer_name: str,
    max_evals: int,
    pop_size: int,
    seed: int,
    progress_cb: Callable[[str, float], None] | None = None,
    stage_prefix: str = "",
) -> dict[str, Any]:
    u0 = params_to_unit(init_theta, specs)
    if optimizer_name == "cma_es":
        opt: RankMuCMAES | MaternGPUCB = RankMuCMAES(len(specs), u0, sigma0=0.22, pop_size=pop_size, seed=seed)
    elif optimizer_name == "gp_ucb":
        opt = MaternGPUCB(len(specs), u0, batch_size=pop_size, n_init_batches=2, kappa=1.85, seed=seed)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    history: list[dict[str, Any]] = []
    best_cost = float("inf")
    best_theta = dict(init_theta)
    best_metrics: dict[str, Any] = {}

    t_loop0 = time.perf_counter()
    # Evaluate exact starting baseline as evaluation #0 and register it with GP surrogate
    m0 = eval_fn(init_theta)
    c0 = float(m0["cost"])
    best_cost = c0
    best_metrics = dict(m0)
    if isinstance(opt, MaternGPUCB):
        opt.tell(u0[None, :], np.array([c0], dtype=np.float64))
    history.append(
        {
            "eval_idx": 0,
            "gen": 0,
            "phase": "baseline",
            "cost": c0,
            "best_so_far": best_cost,
            "elapsed_s": round(time.perf_counter() - t_loop0, 3),
            "params": {k: float(f"{float(v):.6g}") for k, v in init_theta.items()},
            "metrics": m0,
        }
    )

    n_done = 1
    gen = 0
    while n_done < max_evals:
        gen += 1
        cands_u = opt.ask()
        phase_tag = opt.last_ask_phase if isinstance(opt, MaternGPUCB) else "cma_es"
        take = min(len(cands_u), max_evals - n_done)
        costs = np.zeros(len(cands_u), dtype=np.float64)
        for j in range(len(cands_u)):
            if j < take:
                th = unit_to_params(cands_u[j], specs)
                mj = eval_fn(th)
                cj = float(mj["cost"])
                costs[j] = cj
                if cj < best_cost:
                    best_cost = cj
                    best_theta = dict(th)
                    best_metrics = dict(mj)
                history.append(
                    {
                        "eval_idx": n_done,
                        "gen": gen,
                        "phase": phase_tag,
                        "cost": cj,
                        "best_so_far": round(best_cost, 4),
                        "elapsed_s": round(time.perf_counter() - t_loop0, 3),
                        "params": {k: float(f"{float(v):.6g}") for k, v in th.items()},
                        "metrics": mj,
                    }
                )
                n_done += 1
                if progress_cb is not None:
                    progress_cb(
                        f"{stage_prefix}{optimizer_name.upper()} eval {n_done}/{max_evals} · best cost {best_cost:.2f}",
                        min(99.0, 100.0 * n_done / max(max_evals, 1)),
                    )
            else:
                costs[j] = best_cost + 5.0
        if take == len(cands_u):
            opt.tell(cands_u, costs)

    wall_s = time.perf_counter() - t_loop0
    return {
        "optimizer": optimizer_name,
        "n_evaluations": n_done,
        "n_generations": gen,
        "wall_s": round(wall_s, 3),
        "initial_cost": round(c0, 4),
        "best_cost": round(best_cost, 4),
        "cost_reduction_pct": round(100.0 * (1.0 - best_cost / max(c0, 1e-9)), 2),
        "initial_params": {k: float(f"{float(v):.6g}") for k, v in init_theta.items()},
        "best_params": {k: float(f"{float(v):.6g}") for k, v in best_theta.items()},
        "initial_metrics": m0,
        "best_metrics": best_metrics,
        "history": history,
    }


def run_autotuner_campaign(
    *,
    host: str = "192.168.1.10",
    port: int = 5000,
    mock: bool = False,
    mode: str = "both",
    optimizer: str = "auto",
    cvg_evals: int = 50,
    r5f_evals: int = 19,
    fs_hil_hz: float = 125_000.0,
    seed: int = 20261220,
    shared_client: ZUBoardClient | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Execute the live-silicon (or --mock) < 30 s hardware autotuning campaign."""
    owns_client = shared_client is None
    if not mock and owns_client:
        pause_hootl_cockpits((8990, 8991), paused=True)

    t_campaign0 = time.perf_counter()
    receipt: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "mock_calibrated_c99_and_envelope" if mock else "live_zuboard_1cg_silicon",
        "mode": mode,
        "fs_hil_hz": fs_hil_hz,
        "hw": {},
        "cvg_pi": None,
        "r5f_eskf": None,
        "total_wall_s": 0.0,
        "budget_30s_pass": False,
    }

    client: ZUBoardClient | None = None
    try:
        if not mock:
            client = shared_client if shared_client is not None else ZUBoardClient(host=host, port=port, timeout=1.2, mock=False)
            ver = int(client.reg_read(0xEC))
            st = int(client.reg_read(0xE4))
            tcn_st = int(client.reg_read(0xF4))
            tier_nib, ii_min, pl_clk_hz = detect_ftrt_tier(client)
            receipt["hw"] = {
                "version_hex": f"0x{ver:08X}",
                "status_hex": f"0x{st:08X}",
                "tcn_status_hex": f"0x{tcn_st:08X}",
                "tier_detected": tier_nib,
                "pl_clk_mhz": round(pl_clk_hz / 1e6, 3),
                "ii_min": ii_min,
            }

        if mode in ("both", "cvg_pi"):
            if progress_cb is not None:
                progress_cb("Stage A: Initializing 125 kHz PL CVG Triad...", 2.0)
            cvg_opt = "cma_es" if optimizer == "auto" else optimizer
            cvg_eval = SiliconCVGEvaluator(client, fs_hil_hz=fs_hil_hz)
            res_cvg = _run_opt_loop(
                CVG_PI_SPECS,
                CVG_UNTUNED_DEFAULT,
                cvg_eval.evaluate,
                optimizer_name=cvg_opt,
                max_evals=int(cvg_evals),
                pop_size=7,
                seed=seed,
                progress_cb=progress_cb,
                stage_prefix="PL CVG ",
            )
            # Capture rich before/factory/after traces for visual verification
            res_cvg["untuned_trace_eval"] = cvg_eval.evaluate(CVG_UNTUNED_DEFAULT, return_traces=True)
            res_cvg["factory_preset_eval"] = cvg_eval.evaluate(CVG_FACTORY_PRESET, return_traces=True)
            res_cvg["autotuned_trace_eval"] = cvg_eval.evaluate(res_cvg["best_params"], return_traces=True)
            receipt["cvg_pi"] = res_cvg

        if mode in ("both", "r5f_eskf"):
            if progress_cb is not None:
                progress_cb("Stage B: Capturing 125 kHz PL gyro residuals...", 5.0)
            r5f_opt = "gp_ucb" if optimizer == "auto" else optimizer
            r5f_eval = SiliconR5FESKFEvaluator(client, n_train_seeds=2, n_val_seeds=3, fs_hil_hz=fs_hil_hz)
            res_r5f = _run_opt_loop(
                R5F_ESKF_SPECS,
                R5F_UNTUNED_DEFAULT,
                r5f_eval.evaluate,
                optimizer_name=r5f_opt,
                max_evals=int(r5f_evals),
                pop_size=2 if r5f_opt == "gp_ucb" else 4,
                seed=seed + 17,
                progress_cb=progress_cb,
                stage_prefix="R5F ESKF ",
            )
            res_r5f["silicon_residual_capture_s"] = round(r5f_eval.cap_wall_s, 3)
            if progress_cb is not None:
                progress_cb("Stage B: Running held-out 3-seed blackout validation...", 95.0)
            # Independent held-out 3-seed validation check + 3-seed RMS trace capture
            res_r5f["heldout_untuned"] = r5f_eval.evaluate(
                R5F_UNTUNED_DEFAULT, use_validation=True, return_traces=True
            )
            res_r5f["heldout_hand_preset"] = r5f_eval.evaluate(
                R5F_HAND_PRESET, use_validation=True, return_traces=True
            )
            res_r5f["heldout_autotuned"] = r5f_eval.evaluate(
                res_r5f["best_params"], use_validation=True, return_traces=True
            )
            receipt["r5f_eskf"] = res_r5f

    finally:
        if client is not None:
            try:
                restore_postboot_1mhz_axes(client)
            finally:
                if owns_client:
                    client.close()

    total_wall = time.perf_counter() - t_campaign0
    receipt["total_wall_s"] = round(total_wall, 3)
    receipt["budget_30s_pass"] = bool(total_wall < 30.0)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="Live-Silicon <30s CMA-ES / GP-UCB Hardware Autotuner")
    ap.add_argument("--host", default="192.168.1.10")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--mock", action="store_true", help="Run offline using calibrated envelope + C99 R5F firmware")
    ap.add_argument("--mode", choices=["both", "cvg_pi", "r5f_eskf"], default="both")
    ap.add_argument("--optimizer", choices=["auto", "cma_es", "gp_ucb"], default="auto")
    ap.add_argument("--cvg-evals", type=int, default=50)
    ap.add_argument("--r5f-evals", type=int, default=19)
    ap.add_argument("--fs-hil-hz", type=float, default=125_000.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    res = run_autotuner_campaign(
        host=args.host,
        port=args.port,
        mock=args.mock,
        mode=args.mode,
        optimizer=args.optimizer,
        cvg_evals=args.cvg_evals,
        r5f_evals=args.r5f_evals,
        fs_hil_hz=args.fs_hil_hz,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"=== FTRT Hardware Autotuner ({res['source']}) | total_wall={res['total_wall_s']:.2f}s (<30s={res['budget_30s_pass']}) ===")
    if res["cvg_pi"] is not None:
        c = res["cvg_pi"]
        print(
            f"  [Stage A: PL CVG PI ({c['optimizer']}, {c['n_evaluations']} evals in {c['wall_s']:.2f}s)] "
            f"cost {c['initial_cost']:.3f} -> {c['best_cost']:.3f} (-{c['cost_reduction_pct']:.1f}%) | "
            f"factory={c['factory_preset_eval']['cost']:.3f} | "
            f"RMSE {c['initial_metrics']['rmse_all_dps']:.3f} -> {c['best_metrics']['rmse_all_dps']:.3f} dps | "
            f"SY {c['initial_metrics']['sy_rms_mfs']:.3f} -> {c['best_metrics']['sy_rms_mfs']:.3f} mFS"
        )
    if res["r5f_eskf"] is not None:
        r = res["r5f_eskf"]
        hu = r["heldout_untuned"]
        ha = r["heldout_autotuned"]
        hh = r["heldout_hand_preset"]
        print(
            f"  [Stage B: R5F ESKF+GNC ({r['optimizer']}, {r['n_evaluations']} evals in {r['wall_s']:.2f}s)] "
            f"train cost {r['initial_cost']:.3f} -> {r['best_cost']:.3f} (-{r['cost_reduction_pct']:.1f}%) | "
            f"held-out 3D RMSE: untuned={hu['pos_rmse_3d_m']:.2f}m, hand={hh['pos_rmse_3d_m']:.2f}m -> autotuned={ha['pos_rmse_3d_m']:.2f}m | "
            f"TD err: {hu['touchdown_err_3d_m']:.2f}m -> {ha['touchdown_err_3d_m']:.2f}m | "
            f"NEES: {hu['mean_nees_3d']:.2f} -> {ha['mean_nees_3d']:.2f}"
        )
    print(f"Saved receipt -> {args.out}")


if __name__ == "__main__":
    main()
