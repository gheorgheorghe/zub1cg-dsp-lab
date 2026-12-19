"""Pillar 2: Lunar Darkness 3-Beam Coherent Doppler Flash-LiDAR & Crater-Rim HDA.

Physically faithful simulation and closed-loop navigation module for 100% shadowed
Shackleton Crater Rim powered descent (Optical TRN OFF, zero GNSS) driven by paired
live-silicon ZUBoard 1CG 3-axis gyro residual streams.

Key physical components:
  1. ShackletonHazardDEM: Continuous analytical Shackleton rim topography with an
     exact 18+ deg boulder/crater-rim hazard centered on the nominal landing pad
     (0, 0), surrounding steep crater inner slopes (>15 deg), and realistic flat
     safe benches (slope <= 8 deg, roughness <= 0.35 m) within 60..140 m.
  2. DopplerFlashLiDAR: 3 tilted body-frame laser beams spaced 120 deg in azimuth
     on a 15 deg half-cone around -z_body with exact ray-DEM intersection
     (vectorized coarse march + safeguarded secant/bisection refinement), exact
     grazing-incidence dropout (>45 deg) and max-range gating (2500 m), lever-arm
     Doppler velocity physics, WLS 3D body-velocity + AGL inversion, and per-beam
     Mahalanobis outlier gating (d_M > 4.0).
  3. HazardAvoidanceScanner: Triggered once onboard at AGL <= 500 m; acquires
     noisy ray-traced Flash-LiDAR elevation returns over a [-140, +140] m grid
     around the estimated projected impact point (reconstructed strictly using
     estimated p_hat and R_hat), computes finite-difference slope and detrended
     local boulder roughness maps, and selects the optimal safe divert pad.
  4. LunarLidarESKF & closed-loop simulator: Strict anti-cheat 15-state SO(3)
     estimator and powered-descent autopilot that NEVER read ground-truth pose,
     velocity, or attitude.

Regimes supported:
  - selfcal_dark_lidar_hda    : SelfCal silicon + 3-beam Doppler LiDAR + HDA divert
  - selfcal_dark_lidar_no_hda : SelfCal silicon + 3-beam Doppler LiDAR (no HDA)
  - selfcal_dark_pure_ins     : SelfCal silicon pure inertial baseline (LiDAR OFF)
  - consumer_mems_dark_lidar  : Consumer MEMS silicon + 3-beam Doppler LiDAR + HDA
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter

from host.gnc_closed_loop import (
    DEG2RAD,
    G_MOON,
    RAD2DEG,
    ClosedLoopGNCPlant,
    _rot_err_deg,
    _rotvec_to_mat,
    _skew_mat,
)
from host.imu_live_web import _build_effective_tier_cfg, build_lunar_lander_truth

# Canonical Shackleton Crater Rim anchor (matching mission cockpit)
SHACKLETON_LAT_DEG = -89.54
SHACKLETON_LON_DEG = 0.0

REGIME_CONFIGS: dict[str, dict[str, Any]] = {
    "selfcal_dark_lidar_hda": {
        "tier_key": "stage1_v4_selfcal",
        "npz_key": "selfcal_dps",
        "lidar_enabled": True,
        "hda_enabled": True,
        "label": "SelfCal + 3-Beam Doppler LiDAR + HDA Divert",
    },
    "selfcal_dark_lidar_no_hda": {
        "tier_key": "stage1_v4_selfcal",
        "npz_key": "selfcal_dps",
        "lidar_enabled": True,
        "hda_enabled": False,
        "label": "SelfCal + 3-Beam Doppler LiDAR (No HDA)",
    },
    "selfcal_dark_pure_ins": {
        "tier_key": "stage1_v4_selfcal",
        "npz_key": "selfcal_dps",
        "lidar_enabled": False,
        "hda_enabled": False,
        "label": "SelfCal Pure INS (Crater Shadow, LiDAR OFF)",
    },
    "consumer_mems_dark_lidar": {
        "tier_key": "consumer_mems",
        "npz_key": "consumer_mems_dps",
        "lidar_enabled": True,
        "hda_enabled": True,
        "label": "Consumer MEMS + 3-Beam Doppler LiDAR + HDA",
    },
}


@dataclass(frozen=True)
class LunarLidarHDAParams:
    """Physical constants and sensor/HDA configuration for Lunar Darkness descent."""

    g_lunar_mps2: float = G_MOON
    shackleton_lat_deg: float = SHACKLETON_LAT_DEG
    shackleton_lon_deg: float = SHACKLETON_LON_DEG

    # 3-Beam Coherent Doppler Flash-LiDAR geometry & noise
    cone_half_angle_deg: float = 15.0
    max_range_m: float = 2500.0
    max_incidence_deg: float = 45.0
    sigma_r_m: float = 0.05
    sigma_v_mps: float = 0.02
    mahalanobis_thresh: float = 4.0
    lever_arm_b: tuple[float, float, float] = (0.0, 0.0, -0.5)
    coarse_step_m: float = 8.0
    lidar_rate_div: int = 1  # Every physics step (10 Hz when fs_hz=10)

    # Onboard Crater-Rim HDA scanner
    hda_trigger_agl_m: float = 500.0
    hda_grid_half_m: float = 140.0
    hda_grid_step_m: float = 7.0
    hda_max_slope_deg: float = 8.0
    hda_max_roughness_m: float = 0.35
    hda_roughness_patch_m: float = 14.0
    hda_divert_cost_per_m: float = 0.04
    hda_slope_weight: float = 1.0
    hda_roughness_weight: float = 12.0
    divert_blend_s: float = 20.0

    # Physical touchdown & hazard-strike criteria
    hazard_slope_deg: float = 10.0
    hazard_roughness_m: float = 0.35
    footpad_radius_m: float = 4.5
    max_safe_divert_miss_m: float = 15.0
    max_safe_speed_mps: float = 3.8
    max_safe_tilt_deg: float = 10.0

    # Initial orbital handoff dispersions (kept modest & identical across regimes)
    init_vel_sigma_mps: float = 0.02
    accel_bias_jitter_lo: float = 0.7
    accel_bias_jitter_hi: float = 1.3
    init_att_sigma_deg: float = 0.0


def _smoothstep_c1(x: float) -> float:
    """C1 Hermite smoothstep on [0, 1]."""
    u = max(0.0, min(1.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


class ShackletonHazardDEM:
    """Deterministic continuous analytical Shackleton Crater Rim micro-DEM.

    Local coordinates (x, y) are meters East/North relative to nominal landing pad
    (0, 0). z_terrain(x, y) is elevation in meters relative to pad_z.

    Topographic features:
      - Nominal pad (0, 0): Steep East-facing ~19 deg boulder/crater-rim scarp
        plus embedded rim boulders covering radius ~28 m so landings near (0, 0)
        physically exceed safe slope/roughness limits while remaining illuminated
        (<25 deg incidence) from the Eastern descent corridor.
      - Western/Northwestern crater wall (x < -80 m): Steep Shackleton inner wall
        dropping sharply at >16..26 deg.
      - Surrounding safe benches within 60..135 m: Smooth flat ejecta terraces
        near (+80, +38) m, (+64, -72) m, and (-25, +88) m with slope <= 6 deg
        and roughness <= 0.25 m.
      - Deterministic micro-craters and isolated boulders scattered outside the
        safe benches to create a realistic HDA discrimination problem.
    """

    def __init__(self, pad_pos: np.ndarray | None = None, seed: int = 202606) -> None:
        if pad_pos is None:
            self.pad_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        else:
            self.pad_pos = np.asarray(pad_pos, dtype=np.float64).reshape(3).copy()
        self.pad_xy = self.pad_pos[:2]
        self.pad_z = float(self.pad_pos[2])
        self.lat_deg = SHACKLETON_LAT_DEG
        self.lon_deg = SHACKLETON_LON_DEG
        self.seed = int(seed)

        # Central East-facing ~19 deg hazard scarp (z(0,0) = 0, grad_x(0,0) = -A/w).
        # Normal tilts toward +East so approaching rays from East see crisp ~20 deg incidence.
        self._scarp_amp_m = 8.4
        self._scarp_w_m = 21.0
        self._scarp_r_m = 36.0
        self._scarp_ang = 0.12  # slight ENE yaw for natural geology
        self._scarp_ca = math.cos(self._scarp_ang)
        self._scarp_sa = math.sin(self._scarp_ang)

        # Deterministic boulders (x, y, height_m, sigma_m)
        # First 4 populate the nominal pad hazard zone; others pepper unsafe ridges.
        self._boulders = np.array(
            [
                # Nominal pad boulder cluster (radius <= 24 m)
                [6.0, 8.5, 2.6, 5.2],
                [-10.5, -7.0, 2.9, 5.5],
                [14.0, -11.0, 2.2, 4.8],
                [-15.0, 12.0, 2.4, 5.0],
                # Secondary hazard boulders around crater rim
                [28.0, 56.0, 3.1, 6.0],
                [112.0, -18.0, 3.4, 6.5],
                [18.0, -96.0, 2.8, 5.8],
                [-52.0, 28.0, 3.6, 6.2],
                [-46.0, -48.0, 3.2, 5.6],
                [118.0, 72.0, 2.7, 5.5],
                [-72.0, 92.0, 3.0, 6.0],
                [95.0, -108.0, 2.9, 5.8],
            ],
            dtype=np.float64,
        )

        # Deterministic micro-craters: (cx, cy, depth_m, bowl_sigma_m, rim_amp_m)
        self._craters = np.array(
            [
                [35.0, -28.0, 3.8, 13.0, 0.9],
                [-26.0, -56.0, 4.6, 15.0, 1.1],
                [42.0, 88.0, 4.2, 14.5, 1.0],
                [-68.0, -88.0, 5.0, 16.0, 1.2],
                [122.0, 18.0, 4.0, 13.5, 0.9],
            ],
            dtype=np.float64,
        )

        # Gentle safe-bench flattening masks (center x, y, flat radius, blend width)
        # Keep East/NE/SE benches genuinely flat (slope <= 5 deg, roughness <= 0.20 m)
        self._benches = np.array(
            [
                [80.0, 38.0, 22.0, 18.0],
                [64.0, -72.0, 20.0, 16.0],
                [-22.0, 92.0, 18.0, 16.0],
            ],
            dtype=np.float64,
        )

        # Precompute flat Python-float tuples for ultra-fast scalar ray-marching (~10x faster)
        self._boulders_t = [(float(b[0]), float(b[1]), float(b[2]), 1.0 / float(b[3] * b[3])) for b in self._boulders]
        self._craters_t = [
            (
                float(c[0]),
                float(c[1]),
                float(c[2]),
                1.0 / float(c[3] * c[3]),
                float(c[4]),
                1.75 * float(c[3]),
                1.0 / ((0.55 * float(c[3])) ** 2),
            )
            for c in self._craters
        ]
        self._benches_t = [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in self._benches]

    def _raw_height_scalar(self, x: float, y: float) -> float:
        """Pure-math scalar elevation matching _raw_height_and_grad identically."""
        z = 2.2 * math.sin(0.0085 * x + 0.003 * y) * math.cos(0.0025 * x + 0.0062 * y)
        w_coord = -(x + 78.0) - 0.25 * (y - 10.0)
        sig_arg = -40.0 if w_coord < -1040.0 else (40.0 if w_coord > 1040.0 else w_coord / 26.0)
        softp = w_coord if sig_arg > 20.0 else 26.0 * math.log1p(math.exp(sig_arg))
        z += -0.38 * softp
        u_s = x * self._scarp_ca + y * self._scarp_sa
        inv_r2 = 1.0 / (self._scarp_r_m * self._scarp_r_m)
        z += -self._scarp_amp_m * math.tanh(u_s / self._scarp_w_m) * math.exp(-0.5 * (x * x + y * y) * inv_r2)
        for bx, by, bh, inv_s2 in self._boulders_t:
            dx = x - bx
            dy = y - by
            z += bh * math.exp(-0.5 * (dx * dx + dy * dy) * inv_s2)
        for cx, cy, depth, inv_s2, rim_amp, rim_r, inv_rw2 in self._craters_t:
            dx = x - cx
            dy = y - cy
            cr2 = dx * dx + dy * dy
            z -= depth * math.exp(-0.5 * cr2 * inv_s2)
            dr = math.sqrt(cr2 + 1e-12) - rim_r
            z += rim_amp * math.exp(-0.5 * dr * dr * inv_rw2)
        for bx, by, r_flat, r_blend in self._benches_t:
            dx = x - bx
            dy = y - by
            dist = math.sqrt(dx * dx + dy * dy + 1e-12)
            if dist < r_flat + r_blend:
                t = 0.0 if dist <= r_flat else (dist - r_flat) / r_blend
                w = 1.0 - t * t * (3.0 - 2.0 * t)
                z_target = 0.5 + 0.12 * math.sin(0.08 * dx) * math.cos(0.07 * dy)
                z = z * (1.0 - w) + z_target * w
        return z

    def _raw_height_and_grad(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact analytical height and (dz/dx, dz/dy) in local pad-ENU."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        z = np.zeros_like(x, dtype=np.float64)
        gx = np.zeros_like(x, dtype=np.float64)
        gy = np.zeros_like(x, dtype=np.float64)

        # 1. Subtle Shackleton rim regional undulation (~1.5 deg macro curvature)
        k1, k2 = 0.0085, 0.0062
        u1 = k1 * x + 0.003 * y
        u2 = 0.0025 * x + k2 * y
        z += 2.2 * np.sin(u1) * np.cos(u2)
        gx += 2.2 * (k1 * np.cos(u1) * np.cos(u2) - 0.0025 * np.sin(u1) * np.sin(u2))
        gy += 2.2 * (0.003 * np.cos(u1) * np.cos(u2) - k2 * np.sin(u1) * np.sin(u2))

        # 2. Steep Shackleton inner crater wall drop-off toward West/NW (x < -75 m)
        w_coord = -(x + 78.0) - 0.25 * (y - 10.0)
        wall_scale = 26.0
        sig_arg = np.clip(w_coord / wall_scale, -40.0, 40.0)
        sig_w = 1.0 / (1.0 + np.exp(-sig_arg))
        dsig_dw = sig_w * (1.0 - sig_w) / wall_scale
        # Smooth ramp: -0.34 * softplus(w_coord) -> reaches ~18.8 deg steep inner wall
        softp = np.where(sig_arg > 20.0, w_coord, wall_scale * np.log1p(np.exp(sig_arg)))
        dsoftp_dw = sig_w
        # Blend out beyond ~280 m to keep slopes bounded (~22 deg max)
        wall_slope = -0.38
        z += wall_slope * softp
        gx += wall_slope * dsoftp_dw * (-1.0)
        gy += wall_slope * dsoftp_dw * (-0.25)
        del dsig_dw

        # 3. Steep East-facing central hazard scarp at nominal pad (0, 0)
        # h = -A * tanh(u / w) * exp(-r^2 / (2 R^2))
        ca, sa = self._scarp_ca, self._scarp_sa
        u_s = x * ca + y * sa
        r2 = x * x + y * y
        inv_r2 = 1.0 / (self._scarp_r_m * self._scarp_r_m)
        env = np.exp(-0.5 * r2 * inv_r2)
        th = np.tanh(u_s / self._scarp_w_m)
        sech2 = 1.0 - th * th
        A = self._scarp_amp_m
        z += -A * th * env
        dth_du = sech2 / self._scarp_w_m
        dh_dx = -A * env * (dth_du * ca - th * x * inv_r2)
        dh_dy = -A * env * (dth_du * sa - th * y * inv_r2)
        gx += dh_dx
        gy += dh_dy

        # 4. Embedded boulders (smooth Gaussians)
        for bx, by, bh, bs in self._boulders:
            dx = x - bx
            dy = y - by
            inv_s2 = 1.0 / (bs * bs)
            g = bh * np.exp(-0.5 * (dx * dx + dy * dy) * inv_s2)
            z += g
            gx += -g * dx * inv_s2
            gy += -g * dy * inv_s2

        # 5. Deterministic micro-craters (smooth bowl + gentle ejecta rim ring)
        for cx, cy, depth, bs, rim_amp in self._craters:
            dx = x - cx
            dy = y - cy
            cr2 = dx * dx + dy * dy
            inv_s2 = 1.0 / (bs * bs)
            bowl = -depth * np.exp(-0.5 * cr2 * inv_s2)
            z += bowl
            gx += -bowl * dx * inv_s2
            gy += -bowl * dy * inv_s2
            # Rim Gaussian ring centered near r = 1.75 * bs
            rim_r = 1.75 * bs
            rim_w = 0.55 * bs
            inv_rw2 = 1.0 / (rim_w * rim_w)
            cr = np.sqrt(cr2 + 1e-12)
            dr = cr - rim_r
            rim = rim_amp * np.exp(-0.5 * dr * dr * inv_rw2)
            drim_dr = -rim * dr * inv_rw2
            z += rim
            gx += drim_dr * (dx / cr)
            gy += drim_dr * (dy / cr)

        # 6. Apply gentle low-frequency bench flattening where smooth ejecta settled
        # Multiply existing micro-relief inside each bench radius toward a flat level
        for bx, by, r_flat, r_blend in self._benches:
            dx = x - bx
            dy = y - by
            dist = np.sqrt(dx * dx + dy * dy + 1e-12)
            t = np.clip((dist - r_flat) / r_blend, 0.0, 1.0)
            # C1 smoothstep weight: 1.0 inside flat bench, 0.0 outside r_flat + r_blend
            s = t * t * (3.0 - 2.0 * t)
            w = 1.0 - s
            ds_dt = 6.0 * t * (1.0 - t)
            dw_dd = np.where((dist > r_flat) & (dist < r_flat + r_blend), -ds_dt / r_blend, 0.0)
            # Blend elevation smoothly toward subtle natural ejecta plateau with gentle lunar ripples
            z_target = 0.5 + 0.12 * np.sin(0.08 * dx) * np.cos(0.07 * dy)
            gx_t = 0.12 * 0.08 * np.cos(0.08 * dx) * np.cos(0.07 * dy)
            gy_t = -0.12 * 0.07 * np.sin(0.08 * dx) * np.sin(0.07 * dy)
            dz_term = z_target - z
            gx = gx * (1.0 - w) + gx_t * w + dz_term * dw_dd * (dx / dist)
            gy = gy * (1.0 - w) + gy_t * w + dz_term * dw_dd * (dy / dist)
            z = z * (1.0 - w) + z_target * w

        return z, gx, gy

    def height(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        """Terrain elevation (m) relative to pad_z in local pad-ENU coordinates."""
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        z, _, _ = self._raw_height_and_grad(np.asarray(x), np.asarray(y))
        return float(z) if is_scalar else z

    def z_terrain(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        """Alias for height(x, y) in local pad-ENU coordinates."""
        return self.height(x, y)

    def z_world(self, x_w: float | np.ndarray, y_w: float | np.ndarray) -> float | np.ndarray:
        """World-frame terrain elevation (m) at world ENU (x_w, y_w)."""
        return self.pad_z + self.height(np.asarray(x_w) - self.pad_xy[0], np.asarray(y_w) - self.pad_xy[1])

    def grad(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical gradient (dz/dx, dz/dy) in local pad-ENU."""
        _, gx, gy = self._raw_height_and_grad(np.asarray(x), np.asarray(y))
        return gx, gy

    def normal(self, x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
        """Exact unit upward surface normal [nx, ny, nz] at local pad-ENU (x, y)."""
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        _, gx, gy = self._raw_height_and_grad(np.asarray(x), np.asarray(y))
        norm = np.sqrt(1.0 + gx * gx + gy * gy)
        n = np.stack([-gx / norm, -gy / norm, 1.0 / norm], axis=-1)
        return n.reshape(3) if is_scalar else n

    def normal_world(self, x_w: float | np.ndarray, y_w: float | np.ndarray) -> np.ndarray:
        """Exact unit upward surface normal at world ENU (x_w, y_w)."""
        return self.normal(np.asarray(x_w) - self.pad_xy[0], np.asarray(y_w) - self.pad_xy[1])

    def slope_deg(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        """Exact local surface slope in degrees at local pad-ENU (x, y)."""
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        _, gx, gy = self._raw_height_and_grad(np.asarray(x), np.asarray(y))
        slp = np.degrees(np.arctan(np.hypot(gx, gy)))
        return float(slp) if is_scalar else slp

    def slope_deg_world(self, x_w: float | np.ndarray, y_w: float | np.ndarray) -> float | np.ndarray:
        """Exact local surface slope in degrees at world ENU (x_w, y_w)."""
        return self.slope_deg(np.asarray(x_w) - self.pad_xy[0], np.asarray(y_w) - self.pad_xy[1])

    def roughness(
        self, x: float, y: float, patch_radius_m: float = 6.0, grid_n: int = 7
    ) -> float:
        """RMS residual (m) after best-fit plane detrending over a local patch."""
        lin = np.linspace(-float(patch_radius_m), float(patch_radius_m), int(grid_n))
        xx, yy = np.meshgrid(lin, lin, indexing="xy")
        zz = np.asarray(self.height(float(x) + xx, float(y) + yy), dtype=np.float64)
        A = np.column_stack([xx.ravel(), yy.ravel(), np.ones(xx.size, dtype=np.float64)])
        coef, _, _, _ = np.linalg.lstsq(A, zz.ravel(), rcond=None)
        resid = zz.ravel() - A @ coef
        return float(np.std(resid))

    def roughness_world(
        self, x_w: float, y_w: float, patch_radius_m: float = 6.0, grid_n: int = 7
    ) -> float:
        """Local detrended terrain roughness (m) at world ENU (x_w, y_w)."""
        return self.roughness(
            float(x_w) - float(self.pad_xy[0]),
            float(y_w) - float(self.pad_xy[1]),
            patch_radius_m=patch_radius_m,
            grid_n=grid_n,
        )

    def is_hazard(
        self,
        x: float,
        y: float,
        max_slope_deg: float = 10.0,
        max_roughness_m: float = 0.35,
        footpad_radius_m: float = 4.5,
    ) -> bool:
        """True if terrain inside the lander footpad violates slope or roughness limits."""
        # Sample center + 8 perimeter points on the landing gear footprint
        ang = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        px = np.concatenate([[float(x)], float(x) + footpad_radius_m * np.cos(ang)])
        py = np.concatenate([[float(y)], float(y) + footpad_radius_m * np.sin(ang)])
        max_slp = float(np.max(self.slope_deg(px, py)))
        rgh = self.roughness(float(x), float(y), patch_radius_m=max(footpad_radius_m * 1.4, 5.5))
        return bool(max_slp > max_slope_deg or rgh > max_roughness_m)

    def is_hazard_world(
        self,
        x_w: float,
        y_w: float,
        max_slope_deg: float = 10.0,
        max_roughness_m: float = 0.35,
        footpad_radius_m: float = 4.5,
    ) -> bool:
        """World-frame hazard strike check on the actual landing gear footprint."""
        return self.is_hazard(
            float(x_w) - float(self.pad_xy[0]),
            float(y_w) - float(self.pad_xy[1]),
            max_slope_deg=max_slope_deg,
            max_roughness_m=max_roughness_m,
            footpad_radius_m=footpad_radius_m,
        )


def _eval_dem_height_world(dem: Any, x_w: np.ndarray, y_w: np.ndarray) -> np.ndarray:
    """Evaluate world-frame terrain height for ShackletonHazardDEM or generic test DEM."""
    if hasattr(dem, "z_world"):
        return np.asarray(dem.z_world(x_w, y_w), dtype=np.float64)
    if hasattr(dem, "z_terrain"):
        return np.asarray(dem.z_terrain(x_w, y_w), dtype=np.float64)
    return np.asarray(dem.height(x_w, y_w), dtype=np.float64)


def _eval_dem_normal_world(dem: Any, x_w: np.ndarray, y_w: np.ndarray) -> np.ndarray:
    """Evaluate world-frame unit upward surface normal for any DEM protocol."""
    if hasattr(dem, "normal_world"):
        return np.asarray(dem.normal_world(x_w, y_w), dtype=np.float64)
    return np.asarray(dem.normal(x_w, y_w), dtype=np.float64)


class DopplerFlashLiDAR:
    """3-Beam Coherent Doppler Flash-LiDAR with exact ray-DEM intersection & WLS."""

    def __init__(self, params: LunarLidarHDAParams | None = None) -> None:
        self.params = params if params is not None else LunarLidarHDAParams()
        self.cone_half_angle_deg = float(self.params.cone_half_angle_deg)
        self.max_range_m = float(self.params.max_range_m)
        self.max_incidence_deg = float(self.params.max_incidence_deg)
        self.sigma_r_m = float(self.params.sigma_r_m)
        self.sigma_v_mps = float(self.params.sigma_v_mps)
        self.mahalanobis_thresh = float(self.params.mahalanobis_thresh)
        self.r_lever_b = np.asarray(self.params.lever_arm_b, dtype=np.float64).reshape(3)
        self.coarse_step_m = float(self.params.coarse_step_m)

        # 3 laser unit vectors spaced 120 deg in azimuth on a 15 deg half-cone around -z_body
        cone = self.cone_half_angle_deg * DEG2RAD
        sc = math.sin(cone)
        cc = math.cos(cone)
        beams = []
        for i in range(3):
            az = math.radians(120.0 * i)
            beams.append([sc * math.cos(az), sc * math.sin(az), -cc])
        self.u_beams_b = np.asarray(beams, dtype=np.float64)
        # Design matrix A where v_los = A @ (v_b + omega_b x r_lever)
        self.A_los = -self.u_beams_b

    def intersect_beam(
        self,
        p_origin_w: np.ndarray,
        d_w: np.ndarray,
        dem: Any,
        s_max: float | None = None,
        coarse_step_m: float | None = None,
    ) -> tuple[bool, float, np.ndarray, float]:
        """Exact ray-DEM intersection via coarse marching + safeguarded secant/bisection.

        Returns ``(valid_hit, slant_range_m, p_hit_w, incidence_deg)``.
        Checks grazing-incidence dropout (``incidence_deg > max_incidence_deg``) and
        maximum slant range (``s_max``).
        """
        p0 = np.asarray(p_origin_w, dtype=np.float64).reshape(3)
        d = np.asarray(d_w, dtype=np.float64).reshape(3)
        dn = float(np.linalg.norm(d))
        if dn < 1e-12:
            return False, float("nan"), np.full(3, np.nan), float("nan")
        d = d / dn

        s_lim = self.max_range_m if s_max is None else float(s_max)
        step = self.coarse_step_m if coarse_step_m is None else float(coarse_step_m)
        s_min = 0.05

        # Fast exact vertical bounding check for ShackletonHazardDEM (topography stays well
        # within [-150, +60] m of pad_z over the powered descent footprint)
        s_start = s_min
        s_stop = s_lim
        if isinstance(dem, ShackletonHazardDEM):
            pz = dem.pad_z
            if d[2] >= -1e-4 and p0[2] > pz + 80.0:
                return False, float("nan"), np.full(3, np.nan), float("nan")
            if d[2] < -1e-4:
                z_end = p0[2] + s_lim * d[2]
                if z_end > pz + 80.0:
                    return False, float("nan"), np.full(3, np.nan), float("nan")
                # Tight coarse bracket spanning any plausible Shackleton relief [-220, +60] m
                s_hi_b = (pz - 220.0 - p0[2]) / d[2]
                s_lo_b = (pz + 60.0 - p0[2]) / d[2]
                s_start = max(s_min, s_lo_b)
                s_stop = min(s_lim, s_hi_b)
                if s_start >= s_stop:
                    return False, float("nan"), np.full(3, np.nan), float("nan")

        px_off = float(dem.pad_xy[0]) if isinstance(dem, ShackletonHazardDEM) else 0.0
        py_off = float(dem.pad_xy[1]) if isinstance(dem, ShackletonHazardDEM) else 0.0
        pz_off = float(dem.pad_z) if isinstance(dem, ShackletonHazardDEM) else 0.0
        is_shack = isinstance(dem, ShackletonHazardDEM)

        def clearance(s_val: float) -> float:
            x = p0[0] + s_val * d[0]
            y = p0[1] + s_val * d[1]
            z = p0[2] + s_val * d[2]
            if is_shack:
                return z - (pz_off + dem._raw_height_scalar(x - px_off, y - py_off))
            return float(z - _eval_dem_height_world(dem, x, y))

        if clearance(0.0) <= 0.0:
            return False, float("nan"), np.full(3, np.nan), float("nan")

        # Coarse bracket scan to locate the FIRST crossing cleanly
        n_samples = max(8, int(math.ceil((s_stop - s_start) / max(step, 0.5))) + 1)
        if is_shack:
            ds = (s_stop - s_start) / float(n_samples - 1)
            idx = -1
            f_prev = clearance(s_start)
            s_prev = s_start
            if f_prev <= 0.0:
                s_lo, f_lo = 0.0, clearance(0.0)
                s_hi, f_hi = s_start, f_prev
                idx = 0
            else:
                for j in range(1, n_samples):
                    sj = s_start + j * ds
                    fj = clearance(sj)
                    if fj <= 0.0:
                        s_lo, f_lo = s_prev, f_prev
                        s_hi, f_hi = sj, fj
                        idx = j
                        break
                    s_prev, f_prev = sj, fj
            if idx < 0:
                return False, float("nan"), np.full(3, np.nan), float("nan")
        else:
            s_grid = np.linspace(s_start, s_stop, n_samples, dtype=np.float64)
            xs = p0[0] + s_grid * d[0]
            ys = p0[1] + s_grid * d[1]
            zs = p0[2] + s_grid * d[2]
            fs = zs - _eval_dem_height_world(dem, xs, ys)

            hits = np.nonzero(fs <= 0.0)[0]
            if hits.size == 0:
                return False, float("nan"), np.full(3, np.nan), float("nan")

            idx = int(hits[0])
            if idx == 0:
                s_lo, f_lo = 0.0, clearance(0.0)
                s_hi, f_hi = float(s_grid[0]), float(fs[0])
            else:
                s_lo, f_lo = float(s_grid[idx - 1]), float(fs[idx - 1])
                s_hi, f_hi = float(s_grid[idx]), float(fs[idx])

        # Safeguarded secant + bisection refinement (< 1e-7 m accuracy)
        s_mid = s_hi
        for _ in range(40):
            if abs(f_hi - f_lo) > 1e-14:
                s_sec = s_hi - f_hi * (s_hi - s_lo) / (f_hi - f_lo)
            else:
                s_sec = 0.5 * (s_lo + s_hi)
            if s_sec <= s_lo or s_sec >= s_hi:
                s_mid = 0.5 * (s_lo + s_hi)
            else:
                s_mid = s_sec
            f_mid = clearance(s_mid)
            if abs(f_mid) < 1e-7 or (s_hi - s_lo) < 1e-7:
                break
            if f_mid > 0.0:
                s_lo, f_lo = s_mid, f_mid
            else:
                s_hi, f_hi = s_mid, f_mid

        if s_mid > s_lim or not math.isfinite(s_mid):
            return False, float("nan"), np.full(3, np.nan), float("nan")

        p_hit = p0 + s_mid * d
        n_surf = _eval_dem_normal_world(dem, p_hit[0], p_hit[1]).reshape(3)
        n_norm = float(np.linalg.norm(n_surf))
        if n_norm > 1e-12:
            n_surf = n_surf / n_norm
        cos_inc = float(np.clip(abs(np.dot(d, n_surf)), 0.0, 1.0))
        inc_deg = math.acos(cos_inc) * RAD2DEG
        valid = bool(inc_deg <= self.max_incidence_deg)
        return valid, float(s_mid), p_hit, float(inc_deg)

    def intersect_beams_batch(
        self,
        p_origin_w: np.ndarray,
        d_w_batch: np.ndarray,
        dem: Any,
        s_max: float | None = None,
        n_coarse: int = 96,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch ray-DEM intersection for M rays (used by HDA flash scan).

        Returns ``(valid_mask, slant_ranges_m, incidence_deg)`` each of shape ``(M,)``.
        """
        p0 = np.asarray(p_origin_w, dtype=np.float64).reshape(3)
        d = np.asarray(d_w_batch, dtype=np.float64)
        norms = np.linalg.norm(d, axis=1, keepdims=True)
        d = d / np.maximum(norms, 1e-12)
        m = d.shape[0]
        s_lim = self.max_range_m if s_max is None else float(s_max)

        # Estimate bracket around flat-plane intersection to keep coarse search ultra-tight
        pad_z = float(getattr(dem, "pad_z", 0.0))
        h_est = max(p0[2] - pad_z, 10.0)
        s_flat = np.where(d[:, 2] < -1e-3, h_est / np.maximum(-d[:, 2], 1e-3), s_lim)
        s_lo_g = np.clip(s_flat - 180.0, 0.5, s_lim)
        s_hi_g = np.clip(s_flat + 180.0, 1.0, s_lim)

        alpha = np.linspace(0.0, 1.0, int(n_coarse), dtype=np.float64)[None, :]
        s_mat = s_lo_g[:, None] + (s_hi_g - s_lo_g)[:, None] * alpha
        xs = p0[0] + d[:, 0:1] * s_mat
        ys = p0[1] + d[:, 1:2] * s_mat
        zs = p0[2] + d[:, 2:3] * s_mat
        fs = zs - _eval_dem_height_world(dem, xs, ys)

        below = fs <= 0.0
        any_hit = np.any(below, axis=1) & (s_flat <= s_lim + 180.0)
        first_idx = np.argmax(below, axis=1)

        s_lo = np.zeros(m, dtype=np.float64)
        s_hi = np.zeros(m, dtype=np.float64)
        for j in range(2):  # vectorized bracket extraction
            if j == 0:
                idx_prev = np.maximum(first_idx - 1, 0)
                rows = np.arange(m)
                s_lo = np.where(first_idx > 0, s_mat[rows, idx_prev], 0.05)
                s_hi = s_mat[rows, first_idx]

        # Vectorized bisection (18 iterations -> ~0.001 m precision over 360 m bracket)
        active = any_hit.copy()
        s_best = np.full(m, np.nan, dtype=np.float64)
        if np.any(active):
            lo = s_lo[active].copy()
            hi = s_hi[active].copy()
            da = d[active]
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                fm = (p0[2] + da[:, 2] * mid) - _eval_dem_height_world(
                    dem, p0[0] + da[:, 0] * mid, p0[1] + da[:, 1] * mid
                )
                lo = np.where(fm > 0.0, mid, lo)
                hi = np.where(fm <= 0.0, mid, hi)
            s_fin = 0.5 * (lo + hi)
            s_best[active] = s_fin

        valid = any_hit & np.isfinite(s_best) & (s_best <= s_lim)
        inc_deg = np.full(m, np.nan, dtype=np.float64)
        if np.any(valid):
            pv = p0[None, :] + d[valid] * s_best[valid, None]
            ns = _eval_dem_normal_world(dem, pv[:, 0], pv[:, 1])
            cos_inc = np.clip(np.abs(np.sum(d[valid] * ns, axis=1)), 0.0, 1.0)
            inc_v = np.degrees(np.arccos(cos_inc))
            inc_deg[valid] = inc_v
            valid[valid] = inc_v <= self.max_incidence_deg

        return valid, s_best, inc_deg

    def measure(
        self,
        p_true_w: np.ndarray,
        v_true_w: np.ndarray,
        R_true_wb: np.ndarray,
        omega_true_b: np.ndarray,
        dem: Any,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Generate noisy 3-beam range and coherent Doppler velocity measurements."""
        p_origin_w = np.asarray(p_true_w, dtype=np.float64) + R_true_wb @ self.r_lever_b
        v_b_sensor = R_true_wb.T @ np.asarray(v_true_w, dtype=np.float64) + np.cross(
            np.asarray(omega_true_b, dtype=np.float64), self.r_lever_b
        )

        true_ranges = np.full(3, np.nan, dtype=np.float64)
        true_v_los = np.full(3, np.nan, dtype=np.float64)
        meas_ranges = np.full(3, np.nan, dtype=np.float64)
        meas_v_los = np.full(3, np.nan, dtype=np.float64)
        inc_deg = np.full(3, np.nan, dtype=np.float64)
        valid_mask = np.zeros(3, dtype=bool)
        dropout_reasons: list[str] = ["none", "none", "none"]
        hit_points = np.full((3, 3), np.nan, dtype=np.float64)

        for i in range(3):
            d_w = R_true_wb @ self.u_beams_b[i]
            ok, s_hit, p_hit, inc = self.intersect_beam(p_origin_w, d_w, dem)
            inc_deg[i] = inc
            if not math.isfinite(s_hit):
                dropout_reasons[i] = "range_or_miss"
                continue
            hit_points[i] = p_hit
            true_ranges[i] = s_hit
            v_los_true_i = float(-np.dot(self.u_beams_b[i], v_b_sensor))
            true_v_los[i] = v_los_true_i
            if not ok:
                dropout_reasons[i] = "grazing_incidence"
                continue
            valid_mask[i] = True
            meas_ranges[i] = s_hit + float(rng.normal(0.0, self.sigma_r_m))
            meas_v_los[i] = v_los_true_i + float(rng.normal(0.0, self.sigma_v_mps))

        return {
            "ranges_m": meas_ranges,
            "v_los_mps": meas_v_los,
            "valid_mask": valid_mask,
            "dropout_reasons": dropout_reasons,
            "incidence_deg": inc_deg,
            "hit_points_w": hit_points,
            "true_ranges_m": true_ranges,
            "true_v_los_mps": true_v_los,
        }

    def invert_wls(
        self,
        ranges_m: np.ndarray,
        v_los_mps: np.ndarray,
        valid_mask: np.ndarray,
        R_hat_wb: np.ndarray,
        omega_hat_b: np.ndarray | None = None,
        v_prior_w: np.ndarray | None = None,
        P_v_prior: np.ndarray | None = None,
        mahalanobis_thresh: float | None = None,
    ) -> dict[str, Any]:
        """Invert active beams to 3D body/world velocity + AGL using ONLY estimated R_hat.

        Applies per-beam Mahalanobis gating (``d_M > 4.0``) when a velocity prior is
        supplied (or leave-one-out consistency check when >3 beams). Gracefully handles
        3-beam full inversion, 2-beam partial update, and 0/1-beam coasting.
        """
        ranges_m = np.asarray(ranges_m, dtype=np.float64)
        v_los_mps = np.asarray(v_los_mps, dtype=np.float64)
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(v_los_mps) & np.isfinite(ranges_m)
        omega_h = np.zeros(3, dtype=np.float64) if omega_hat_b is None else np.asarray(omega_hat_b, dtype=np.float64)
        m_thresh = self.mahalanobis_thresh if mahalanobis_thresh is None else float(mahalanobis_thresh)
        lever_v_b = np.cross(omega_h, self.r_lever_b)

        # Per-beam Mahalanobis gating against prior world velocity (if provided)
        d_m = np.full(3, np.nan, dtype=np.float64)
        gated_mask = valid.copy()
        n_rejected = 0
        if v_prior_w is not None:
            vp = np.asarray(v_prior_w, dtype=np.float64).reshape(3)
            Pv = (
                np.eye(3, dtype=np.float64) * (1.0**2)
                if P_v_prior is None
                else np.asarray(P_v_prior, dtype=np.float64).reshape(3, 3)
            )
            sig2 = self.sigma_v_mps**2
            for i in range(3):
                if not valid[i]:
                    continue
                v_los_pred = float(-np.dot(self.u_beams_b[i], R_hat_wb.T @ vp + lever_v_b))
                h_w = -R_hat_wb @ self.u_beams_b[i]
                S_i = float(h_w @ Pv @ h_w + sig2)
                dm_i = abs(float(v_los_mps[i]) - v_los_pred) / math.sqrt(max(S_i, 1e-12))
                d_m[i] = dm_i
                if dm_i > m_thresh:
                    gated_mask[i] = False
                    n_rejected += 1

        active_idx = np.nonzero(gated_mask)[0]
        n_act = int(active_idx.size)

        # AGL estimate from vertical projection of active slant ranges under ESTIMATED R_hat
        agl_est = float("nan")
        if n_act > 0:
            agl_samples = []
            for i in active_idx:
                d_w_hat = R_hat_wb @ self.u_beams_b[i]
                # Positive downward projection -d_w_hat[2]
                proj = max(-float(d_w_hat[2]), 1e-3)
                agl_samples.append(float(ranges_m[i]) * proj - float((R_hat_wb @ self.r_lever_b)[2]))
            agl_est = float(np.mean(agl_samples))

        w_var = 1.0 / max(self.sigma_v_mps**2, 1e-12)
        if n_act == 3:
            A = self.A_los[active_idx]
            y = v_los_mps[active_idx]
            # Weighted least squares: (A^T W A) v_sensor = A^T W y
            AtWA = (A.T * w_var) @ A
            AtWy = (A.T * w_var) @ y
            P_vb = np.linalg.inv(AtWA)
            v_sensor_hat = P_vb @ AtWy
            v_b_hat = v_sensor_hat - lever_v_b
            # Project body velocity to world frame using ESTIMATED attitude R_hat_wb!
            v_w_hat = R_hat_wb @ v_b_hat
            return {
                "mode": "full_3beam",
                "active_count": n_act,
                "active_idx": active_idx,
                "gated_mask": gated_mask,
                "n_rejected": n_rejected,
                "mahalanobis_d": d_m,
                "v_b_hat": v_b_hat,
                "v_w_hat": v_w_hat,
                "P_v_b": P_vb,
                "agl_est_m": agl_est,
            }

        if n_act in (1, 2):
            A = self.A_los[active_idx]
            y = v_los_mps[active_idx]
            # Prior-regularized partial update when prior velocity is supplied
            if v_prior_w is not None:
                v_b_prior = R_hat_wb.T @ np.asarray(v_prior_w, dtype=np.float64)
                Pv_b = (
                    np.eye(3, dtype=np.float64)
                    if P_v_prior is None
                    else R_hat_wb.T @ np.asarray(P_v_prior, dtype=np.float64) @ R_hat_wb
                )
                Pv_b_inv = np.linalg.inv(Pv_b + np.eye(3) * 1e-9)
                AtWA = (A.T * w_var) @ A + Pv_b_inv
                AtWy = (A.T * w_var) @ (y - A @ lever_v_b) + Pv_b_inv @ v_b_prior
                P_vb = np.linalg.inv(AtWA)
                v_b_hat = P_vb @ AtWy
                v_w_hat = R_hat_wb @ v_b_hat
            else:
                v_b_hat = np.full(3, np.nan, dtype=np.float64)
                v_w_hat = np.full(3, np.nan, dtype=np.float64)
                P_vb = np.full((3, 3), np.nan, dtype=np.float64)
            return {
                "mode": f"partial_{n_act}beam",
                "active_count": n_act,
                "active_idx": active_idx,
                "gated_mask": gated_mask,
                "n_rejected": n_rejected,
                "mahalanobis_d": d_m,
                "v_b_hat": v_b_hat,
                "v_w_hat": v_w_hat,
                "P_v_b": P_vb,
                "agl_est_m": agl_est,
            }

        return {
            "mode": "coast",
            "active_count": 0,
            "active_idx": active_idx,
            "gated_mask": gated_mask,
            "n_rejected": n_rejected,
            "mahalanobis_d": d_m,
            "v_b_hat": np.full(3, np.nan, dtype=np.float64),
            "v_w_hat": np.full(3, np.nan, dtype=np.float64),
            "P_v_b": np.full((3, 3), np.nan, dtype=np.float64),
            "agl_est_m": float("nan"),
        }


def _compute_slope_and_roughness_2d(
    z_grid: np.ndarray, step_m: float, patch_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D finite-difference slope (deg) and detrended local roughness (m)."""
    # Replace NaNs locally for gradient computation, then propagate NaN mask back
    nan_mask = ~np.isfinite(z_grid)
    z_fill = np.where(nan_mask, 0.0, z_grid)

    dz_dy, dz_dx = np.gradient(z_fill, step_m, edge_order=2)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

    # Local plane-detrended residual std via smoothed first-order slope estimate:
    # Approximate local residual relative to neighborhood smoothed plane
    win = max(3, int(round(patch_m / max(step_m, 1e-3))))
    if win % 2 == 0:
        win += 1
    z_smooth = uniform_filter(z_fill, size=win, mode="nearest")
    resid = z_fill - z_smooth
    mean_r = uniform_filter(resid, size=win, mode="nearest")
    mean_r2 = uniform_filter(resid * resid, size=win, mode="nearest")
    var_r = np.maximum(mean_r2 - mean_r * mean_r, 0.0)
    rough_m = np.sqrt(var_r)

    # Mark any cell touching a NaN dropout inside its stencil as invalid
    if np.any(nan_mask):
        invalid_frac = uniform_filter(nan_mask.astype(np.float64), size=win, mode="constant", cval=1.0)
        slope_deg = np.where(nan_mask, np.nan, slope_deg)
        rough_m = np.where(invalid_frac > 0.05, np.nan, rough_m)
    return slope_deg, rough_m


def compute_hda_map_grid(
    dem: ShackletonHazardDEM,
    grid_half_m: float = 140.0,
    grid_step_m: float = 7.0,
    max_slope_deg: float = 8.0,
    max_roughness_m: float = 0.35,
    center_xy: tuple[float, float] = (0.0, 0.0),
    divert_cost_per_m: float = 0.04,
) -> dict[str, Any]:
    """Evaluate ShackletonHazardDEM HDA slope, roughness, safety & cost grids for viz/oracle."""
    xs = np.arange(-grid_half_m, grid_half_m + 0.5 * grid_step_m, grid_step_m, dtype=np.float64)
    ys = np.arange(-grid_half_m, grid_half_m + 0.5 * grid_step_m, grid_step_m, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    z_grid = np.asarray(dem.height(xx, yy), dtype=np.float64)

    # Exact analytical slope + exact local detrended roughness
    slope_grid = np.asarray(dem.slope_deg(xx, yy), dtype=np.float64)
    # Match lander footpad roughness scale
    rough_grid = np.zeros_like(z_grid)
    for iy in range(yy.shape[0]):
        for ix in range(xx.shape[1]):
            rough_grid[iy, ix] = dem.roughness(float(xx[iy, ix]), float(yy[iy, ix]), patch_radius_m=6.3)

    dist = np.hypot(xx - float(center_xy[0]), yy - float(center_xy[1]))
    safe_mask = (slope_grid <= max_slope_deg) & (rough_grid <= max_roughness_m)
    cost_map = slope_grid + 12.0 * rough_grid + divert_cost_per_m * dist
    cost_safe = np.where(safe_mask, cost_map, np.inf)

    best_iy, best_ix = np.unravel_index(int(np.argmin(cost_safe if np.any(safe_mask) else cost_map)), cost_map.shape)
    nom_slope = float(dem.slope_deg(center_xy[0], center_xy[1]))
    nom_rough = float(dem.roughness(center_xy[0], center_xy[1], patch_radius_m=6.3))

    return {
        "x_m": xs.tolist(),
        "y_m": ys.tolist(),
        "z_m": z_grid.tolist(),
        "slope_deg": slope_grid.tolist(),
        "roughness_m": rough_grid.tolist(),
        "safe_mask": safe_mask.astype(int).tolist(),
        "cost_map": cost_map.tolist(),
        "best_xy_m": [float(xs[best_ix]), float(ys[best_iy])],
        "best_slope_deg": float(slope_grid[best_iy, best_ix]),
        "best_roughness_m": float(rough_grid[best_iy, best_ix]),
        "best_dist_m": float(dist[best_iy, best_ix]),
        "nominal_slope_deg": nom_slope,
        "nominal_roughness_m": nom_rough,
        "safe_area_pct": round(100.0 * float(np.mean(safe_mask)), 1),
    }


class HazardAvoidanceScanner:
    """Onboard Crater-Rim HDA scanner using noisy Flash-LiDAR elevation returns."""

    def __init__(self, params: LunarLidarHDAParams | None = None) -> None:
        self.params = params if params is not None else LunarLidarHDAParams()

    def scan_and_select(
        self,
        p_true_w: np.ndarray,
        R_true_wb: np.ndarray,
        p_hat_w: np.ndarray,
        R_hat_wb: np.ndarray,
        pad_est_w: np.ndarray,
        dem: ShackletonHazardDEM,
        lidar: DopplerFlashLiDAR,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Scan [-140, +140] m grid around estimated pad using noisy Flash-LiDAR returns.

        Strict anti-cheat invariant:
          - Laser rays originate from physical lander pose ``(p_true_w, R_true_wb)``
            and intersect ``dem`` with exact grazing dropout (>45 deg) and range noise.
          - Onboard 3D elevation map is reconstructed strictly from ``(p_hat_w, R_hat_wb)``
            and noisy slant ranges ``rho_meas``.
          - Divert target selection inspects ONLY the noisy reconstructed map!
        """
        half = float(self.params.hda_grid_half_m)
        step = float(self.params.hda_grid_step_m)
        xs_rel = np.arange(-half, half + 0.5 * step, step, dtype=np.float64)
        ys_rel = np.arange(-half, half + 0.5 * step, step, dtype=np.float64)
        gx_w, gy_w = np.meshgrid(pad_est_w[0] + xs_rel, pad_est_w[1] + ys_rel, indexing="xy")
        ny, nx = gx_w.shape

        # Aim beams from estimated lander position toward each target cell on the estimated pad plane
        p_est = np.asarray(p_hat_w, dtype=np.float64).reshape(3)
        p_tru = np.asarray(p_true_w, dtype=np.float64).reshape(3)
        aim_w = np.column_stack(
            [gx_w.ravel() - p_est[0], gy_w.ravel() - p_est[1], np.full(nx * ny, pad_est_w[2] - p_est[2])]
        )
        aim_norm = np.linalg.norm(aim_w, axis=1, keepdims=True)
        d_est_w = aim_w / np.maximum(aim_norm, 1e-9)

        # Convert aimed directions into body frame under R_hat_wb (real physical gimbal steering!)
        u_scan_b = (R_hat_wb.T @ d_est_w.T).T
        # Actual physical laser direction in world frame rotates with TRUE attitude R_true_wb
        d_true_w = (R_true_wb @ u_scan_b.T).T

        # Intersect real DEM from true lander position with grazing-incidence dropout
        p_origin_true = p_tru + R_true_wb @ lidar.r_lever_b
        valid, s_true, inc_deg = lidar.intersect_beams_batch(p_origin_true, d_true_w, dem)

        # Add LiDAR range noise strictly to valid hits
        rho_meas = np.full_like(s_true, np.nan)
        n_val = int(np.sum(valid))
        if n_val > 0:
            rho_meas[valid] = s_true[valid] + rng.normal(0.0, lidar.sigma_r_m, size=n_val)

        # Reconstruct 3D elevation map strictly from ESTIMATED (p_hat_w, R_hat_wb)
        p_origin_hat = p_est + R_hat_wb @ lidar.r_lever_b
        p_meas_w = p_origin_hat[None, :] + rho_meas[:, None] * d_est_w
        z_meas_grid = p_meas_w[:, 2].reshape(ny, nx) - float(pad_est_w[2])

        # Compute 2D finite-difference slope & detrended local roughness from noisy scan
        slope_deg, rough_m = _compute_slope_and_roughness_2d(
            z_meas_grid, step_m=step, patch_m=self.params.hda_roughness_patch_m
        )

        # Require finite slope & roughness within safe thresholds + conservative 1-cell hazard buffer
        raw_safe = (
            np.isfinite(slope_deg)
            & np.isfinite(rough_m)
            & (slope_deg <= self.params.hda_max_slope_deg)
            & (rough_m <= self.params.hda_max_roughness_m)
        )
        # Safety erosion: prefer cells whose 3x3 neighborhood is also safe (footpad margin)
        neigh_safe = uniform_filter(raw_safe.astype(np.float64), size=3, mode="constant", cval=0.0)
        buffered_safe = raw_safe & (neigh_safe >= 0.85)

        dist_m = np.hypot(gx_w - pad_est_w[0], gy_w - pad_est_w[1])
        cost = (
            self.params.hda_slope_weight * np.where(np.isfinite(slope_deg), slope_deg, 99.0)
            + self.params.hda_roughness_weight * np.where(np.isfinite(rough_m), rough_m, 9.9)
            + self.params.hda_divert_cost_per_m * dist_m
        )

        fallback_used = False
        if np.any(buffered_safe):
            cand_cost = np.where(buffered_safe, cost, np.inf)
            best_flat = int(np.argmin(cand_cost))
        elif np.any(raw_safe):
            cand_cost = np.where(raw_safe, cost, np.inf)
            best_flat = int(np.argmin(cand_cost))
        else:
            fallback_used = True
            best_flat = int(np.argmin(cost))

        bi, bj = np.unravel_index(best_flat, (ny, nx))
        divert_pad_est_w = np.array(
            [
                float(gx_w[bi, bj]),
                float(gy_w[bi, bj]),
                float(pad_est_w[2] + (z_meas_grid[bi, bj] if math.isfinite(z_meas_grid[bi, bj]) else 0.0)),
            ],
            dtype=np.float64,
        )
        divert_offset_xy = divert_pad_est_w[:2] - pad_est_w[:2]

        # Post-hoc reference only (NEVER fed back to autopilot or estimator!):
        # actual world point struck by the laser beam corresponding to cell (bi, bj)
        d_sel_true = d_true_w[best_flat]
        s_sel_true = float(s_true[best_flat]) if math.isfinite(s_true[best_flat]) else float("nan")
        if math.isfinite(s_sel_true):
            divert_pad_true_w = p_origin_true + s_sel_true * d_sel_true
        else:
            divert_pad_true_w = np.array(
                [divert_pad_est_w[0], divert_pad_est_w[1], float(dem.z_world(divert_pad_est_w[0], divert_pad_est_w[1]))],
                dtype=np.float64,
            )

        return {
            "divert_pad_est_w": divert_pad_est_w,
            "divert_offset_xy": divert_offset_xy,
            "divert_dist_m": float(np.linalg.norm(divert_offset_xy)),
            "divert_pad_true_w": divert_pad_true_w,
            "scan_valid_pct": round(100.0 * float(np.mean(valid)), 1),
            "safe_cell_pct": round(100.0 * float(np.mean(raw_safe)), 1),
            "est_slope_deg": float(slope_deg[bi, bj]) if math.isfinite(slope_deg[bi, bj]) else float("nan"),
            "est_roughness_m": float(rough_m[bi, bj]) if math.isfinite(rough_m[bi, bj]) else float("nan"),
            "fallback_used": fallback_used,
            "x_rel_m": xs_rel.tolist(),
            "y_rel_m": ys_rel.tolist(),
            "z_scan_m": np.where(np.isfinite(z_meas_grid), z_meas_grid, None).tolist(),
            "slope_deg_grid": np.where(np.isfinite(slope_deg), slope_deg, None).tolist(),
            "roughness_m_grid": np.where(np.isfinite(rough_m), rough_m, None).tolist(),
            "safe_mask": raw_safe.astype(int).tolist(),
            "cost_grid": cost.tolist(),
            "selected_idx": [int(bi), int(bj)],
            "mean_inc_deg": float(np.nanmean(inc_deg)) if np.any(np.isfinite(inc_deg)) else float("nan"),
        }


class LunarLidarESKF:
    """Zero-cheat 15-state SO(3) Error-State Kalman Filter for Lunar Doppler LiDAR.

    State vector error ordering: [dp(3), dv(3), dtheta(3), dba(3), dbg(3)].
    Accepts ONLY noisy IMU streams and Flash-LiDAR measurements; never reads truth.
    """

    def __init__(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        R0: np.ndarray,
        tier_key: str,
        tier_cfg: dict[str, Any],
        g_lunar_mps2: float = G_MOON,
    ) -> None:
        self.p = np.asarray(p0, dtype=np.float64).reshape(3).copy()
        self.v = np.asarray(v0, dtype=np.float64).reshape(3).copy()
        self.R = np.asarray(R0, dtype=np.float64).reshape(3, 3).copy()
        self.ba = np.zeros(3, dtype=np.float64)
        self.bg = np.zeros(3, dtype=np.float64)
        self.tier_cfg = tier_cfg
        self.g_up = np.array([0.0, 0.0, float(g_lunar_mps2)], dtype=np.float64)

        bg_std = {"stage1_v4_selfcal": 3e-5, "tactical_uncal_130": 6e-4, "consumer_mems": 2.5e-3}.get(
            tier_key, 1e-4
        )
        ba_std = {"stage1_v4_selfcal": 0.002, "tactical_uncal_130": 0.015, "consumer_mems": 0.04}.get(
            tier_key, 0.005
        )
        self.P = np.diag(
            [0.2**2] * 3
            + [0.10**2] * 3
            + [0.003**2] * 3
            + [ba_std**2] * 3
            + [bg_std**2] * 3
        ).astype(np.float64)

    def _joseph_update(self, y_res: np.ndarray, H: np.ndarray, R_cov: np.ndarray) -> None:
        S = H @ self.P @ H.T + R_cov
        K = self.P @ H.T @ np.linalg.inv(S)
        # Schmidt-Kalman gain decoupling: measurements with zero horizontal position
        # sensitivity (e.g. Doppler velocity / AGL) must NOT whip unobservable p[0:2]
        # through accumulated cross-covariance. Joseph form remains strictly PSD for any K.
        if not np.any(H[:, 0:2]):
            K[0:2, :] = 0.0
        dx = K @ y_res
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = self.R @ _rotvec_to_mat(dx[6:9])
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]
        I_KH = np.eye(15, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def propagate(self, dt: float, w_meas_rads: np.ndarray, f_meas_mps2: np.ndarray) -> None:
        """Strapdown INS propagation + ESKF covariance prediction."""
        wm = np.asarray(w_meas_rads, dtype=np.float64) - self.bg
        fm = np.asarray(f_meas_mps2, dtype=np.float64) - self.ba

        dR = _rotvec_to_mat(wm * dt)
        R_next = self.R @ dR
        a_w = 0.5 * (self.R @ fm + R_next @ fm) - self.g_up
        v_next = self.v + a_w * dt
        p_next = self.p + 0.5 * (self.v + v_next) * dt
        self.p, self.v, self.R = p_next, v_next, R_next

        sig_a = max(float(self.tier_cfg["accel_noise_mps2"]), 0.005)
        sig_g = max(float(self.tier_cfg["arw_dps_sqrt_hz"]) * DEG2RAD * 3.0, 5e-5)
        F = np.eye(15, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -self.R @ _skew_mat(fm) * dt
        F[3:6, 9:12] = -self.R * dt
        F[6:9, 6:9] = dR.T
        F[6:9, 12:15] = -np.eye(3) * dt

        Q = np.zeros((15, 15), dtype=np.float64)
        Q[3:6, 3:6] = np.eye(3) * (sig_a**2) * dt
        Q[6:9, 6:9] = np.eye(3) * (sig_g**2) * dt
        Q[9:12, 9:12] = np.eye(3) * (2e-5**2) * dt
        Q[12:15, 12:15] = np.eye(3) * (max(float(self.tier_cfg["rrw_dps_sqrt_s"]) * DEG2RAD, 1e-7) ** 2) * dt
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def update_lidar_beams(
        self,
        meas: dict[str, Any],
        lidar: DopplerFlashLiDAR,
        omega_hat_b: np.ndarray,
        est_ground_z: float,
    ) -> dict[str, Any]:
        """Apply exact per-beam Mahalanobis-gated Doppler LOS velocity & AGL updates.

        Handles 3-beam full velocity, 1/2-beam partial updates during grazing dropout,
        and 0-beam coasting cleanly. Uses ONLY estimated ``self.R`` and ``omega_hat_b``.
        """
        inv_res = lidar.invert_wls(
            ranges_m=meas["ranges_m"],
            v_los_mps=meas["v_los_mps"],
            valid_mask=meas["valid_mask"],
            R_hat_wb=self.R,
            omega_hat_b=omega_hat_b,
            v_prior_w=self.v,
            P_v_prior=self.P[3:6, 3:6],
        )
        active_idx = inv_res["active_idx"]
        if len(active_idx) == 0:
            return inv_res

        # Exact scalar Doppler LOS measurement rows h_i(x) = -u_b_i^T (R^T v + w_hat x r_lever)
        lever_v_b = np.cross(omega_hat_b, lidar.r_lever_b)
        v_b_hat = self.R.T @ self.v
        rows_H = []
        rows_y = []
        for i in active_idx:
            u_b = lidar.u_beams_b[i]
            h_pred = float(-np.dot(u_b, v_b_hat + lever_v_b))
            H_i = np.zeros(15, dtype=np.float64)
            H_i[3:6] = -(u_b @ self.R.T)
            H_i[6:9] = -(u_b @ _skew_mat(v_b_hat))
            rows_H.append(H_i)
            rows_y.append(float(meas["v_los_mps"][i]) - h_pred)

        H_d = np.vstack(rows_H)
        y_d = np.asarray(rows_y, dtype=np.float64)
        R_d = np.eye(len(active_idx), dtype=np.float64) * (lidar.sigma_v_mps**2)
        self._joseph_update(y_d, H_d, R_d)

        # Slant-range AGL altimeter update against estimated landing surface elevation
        agl_est = inv_res["agl_est_m"]
        if math.isfinite(agl_est):
            # Account conservatively for terrain relief uncertainty (~1.5 m)
            sig_alt = max(lidar.sigma_r_m, 1.5)
            z_meas = float(est_ground_z) + agl_est
            H_z = np.zeros((1, 15), dtype=np.float64)
            H_z[0, 2] = 1.0
            R_z = np.array([[sig_alt**2]], dtype=np.float64)
            inn_z = z_meas - float(self.p[2])
            S_z = float((H_z @ self.P @ H_z.T + R_z)[0, 0])
            if abs(inn_z) / math.sqrt(max(S_z, 1e-12)) <= max(lidar.mahalanobis_thresh, 6.0):
                self._joseph_update(np.array([inn_z]), H_z, R_z)

        return inv_res


def _load_silicon_stream(
    silicon_npz: str | Path, npz_key: str, n_steps: int, n_shots: int | None = None
) -> tuple[np.ndarray, str]:
    """Load (N, n_steps, 3) gyro residual stream in deg/s without altering variance."""
    path = Path(silicon_npz)
    d = np.load(path, allow_pickle=True)
    arr = np.asarray(d[npz_key], dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (N, T, 3) array for key '{npz_key}', got {arr.shape}")
    if n_shots is not None:
        arr = arr[: int(n_shots)]
    if arr.shape[1] >= n_steps:
        out = arr[:, :n_steps, :].copy()
    else:
        x_in = np.linspace(0.0, 1.0, arr.shape[1])
        x_out = np.linspace(0.0, 1.0, n_steps)
        out = np.empty((arr.shape[0], n_steps, 3), dtype=np.float64)
        for r in range(arr.shape[0]):
            for ax in range(3):
                out[r, :, ax] = np.interp(x_out, x_in, arr[r, :, ax])
    return out, str(path)


def run_lunar_lidar_hda_episode(
    regime: str,
    gyro_res_dps: np.ndarray,
    seed: int = 202606,
    params: LunarLidarHDAParams | None = None,
    truth: dict[str, Any] | None = None,
    dem: ShackletonHazardDEM | None = None,
    record_history: bool = False,
) -> dict[str, Any]:
    """Run one closed-loop 6-DOF Shackleton Crater descent under the specified regime.

    Anti-cheat invariant:
      - ``LunarLidarESKF``, ``DopplerFlashLiDAR.invert_wls``, ``HazardAvoidanceScanner``,
        and ``ClosedLoopGNCPlant.step`` receive ONLY estimated state and noisy measurements.
      - Ground truth ``plant.p/v/R`` is used ONLY for physical dynamics integration,
        generating real physical ray-DEM intersections, and post-hoc touchdown scoring.
    """
    if regime not in REGIME_CONFIGS:
        raise ValueError(f"Unknown regime '{regime}'. Expected one of {sorted(REGIME_CONFIGS)}")
    cfg = REGIME_CONFIGS[regime]
    prm = params if params is not None else LunarLidarHDAParams()
    tr = truth if truth is not None else build_lunar_lander_truth(duration_s=240.0, fs_hz=10.0)
    dem_obj = dem if dem is not None else ShackletonHazardDEM(pad_pos=tr["pos_w"][-1])

    tier_key = str(cfg["tier_key"])
    lidar_enabled = bool(cfg["lidar_enabled"])
    hda_enabled = bool(cfg["hda_enabled"])
    eff_tier, _ = _build_effective_tier_cfg(tier_key, {})

    dt = 1.0 / float(tr["fs_hz"])
    n_steps = len(tr["t"])
    g_res = np.asarray(gyro_res_dps, dtype=np.float64)
    if g_res.shape[0] < n_steps:
        x_in = np.linspace(0.0, 1.0, g_res.shape[0])
        x_out = np.linspace(0.0, 1.0, n_steps)
        g_pad = np.empty((n_steps, 3), dtype=np.float64)
        for ax in range(3):
            g_pad[:, ax] = np.interp(x_out, x_in, g_res[:, ax])
        g_res = g_pad
    else:
        g_res = g_res[:n_steps]

    t_end = float(tr["t"][-1])
    a_ref_all = np.zeros_like(tr["vel_w"])
    a_ref_all[:-1] = (tr["vel_w"][1:] - tr["vel_w"][:-1]) / dt
    a_ref_all[-1] = a_ref_all[-2]

    rng = np.random.default_rng(int(seed))
    lidar = DopplerFlashLiDAR(prm)
    scanner = HazardAvoidanceScanner(prm)
    plant = ClosedLoopGNCPlant("lunar_lander", tr, 0)
    plant.g_mag = float(prm.g_lunar_mps2)
    plant.g_up = np.array([0.0, 0.0, float(prm.g_lunar_mps2)], dtype=np.float64)

    # Apply realistic modest orbital handoff velocity dispersion (unknown to nav!)
    ab_base = np.array(eff_tier["accel_bias_mps2"], dtype=np.float64)
    ab_shot = ab_base * rng.uniform(prm.accel_bias_jitter_lo, prm.accel_bias_jitter_hi, size=3)
    an_std = float(eff_tier["accel_noise_mps2"])
    v0_err = rng.normal(0.0, prm.init_vel_sigma_mps, size=3)
    plant.v = plant.v + v0_err

    nav = LunarLidarESKF(
        p0=tr["pos_w"][0],
        v0=tr["vel_w"][0],
        R0=tr["R_wb"][0],
        tier_key=tier_key,
        tier_cfg=eff_tier,
        g_lunar_mps2=prm.g_lunar_mps2,
    )

    p_hat = nav.p.copy()
    v_hat = nav.v.copy()
    R_hat = nav.R.copy()
    w_hat = plant.w.copy()

    nominal_pad_w = tr["pos_w"][-1].astype(np.float64).copy()
    divert_offset_xy = np.zeros(2, dtype=np.float64)
    divert_pad_est_w = nominal_pad_w.copy()
    divert_pad_true_w = nominal_pad_w.copy()
    est_ground_z = float(nominal_pad_w[2])
    hda_triggered = False
    hda_trigger_t = float("nan")
    hda_result: dict[str, Any] | None = None

    total_beam_slots = 0
    total_beam_dropouts = 0
    total_mahalanobis_rejects = 0
    peak_att_err_deg = 0.0
    lidar_lock_steps = 0
    divert_z_offset = 0.0

    # History buffers (only populated when record_history=True)
    hist_t: list[float] = []
    hist_px: list[float] = []
    hist_py: list[float] = []
    hist_pz: list[float] = []
    hist_ex: list[float] = []
    hist_ey: list[float] = []
    hist_ez: list[float] = []
    hist_att_err: list[float] = []
    hist_tilt: list[float] = []
    hist_tvc: list[float] = []
    hist_beams: list[int] = []
    hist_agl: list[float] = []
    hist_vel_err: list[float] = []

    t_prev = 0.0
    steps_run = 0
    for k in range(n_steps):
        steps_run += 1
        t_cur = float(tr["t"][k])

        # Compute smoothly blended guidance target after onboard HDA divert selection
        blend = (
            _smoothstep_c1((t_cur - hda_trigger_t) / max(prm.divert_blend_s, 1.0))
            if hda_triggered and math.isfinite(hda_trigger_t)
            else 0.0
        )
        p_ref_k = tr["pos_w"][k].astype(np.float64).copy()
        p_ref_k[0] += divert_offset_xy[0] * blend
        p_ref_k[1] += divert_offset_xy[1] * blend
        p_ref_k[2] += divert_z_offset * blend

        w_prev = plant.w.copy()
        # Closed-loop plant step uses EXCLUSIVELY estimated (p_hat, v_hat, R_hat, w_hat)
        plant.step(
            dt,
            p_ref_k,
            tr["vel_w"][k],
            a_ref_all[k],
            tr["R_wb"][k],
            tr["w_b"][k],
            p_hat,
            v_hat,
            R_hat,
            w_hat,
            t_cur,
            t_end,
        )

        # Interval-midpoint true angular rate + actual body specific force (zero k=0 bug!)
        w_mid = 0.5 * (w_prev + plant.w)
        wm = w_mid + g_res[k] * DEG2RAD
        fm = plant.f_b + ab_shot + rng.normal(0.0, an_std, size=3)

        nav.propagate(dt, wm, fm)
        omega_hat_b = wm - nav.bg

        # 3-Beam Coherent Doppler Flash-LiDAR measurement & ESKF update
        active_beams_k = 0
        if lidar_enabled and (k % max(int(prm.lidar_rate_div), 1) == 0):
            meas = lidar.measure(plant.p, plant.v, plant.R, w_mid, dem_obj, rng)
            # Only track dropout statistics once vehicle is nominally inside max range
            if np.any(np.isfinite(meas["true_ranges_m"])):
                total_beam_slots += 3
                total_beam_dropouts += int(3 - np.sum(meas["valid_mask"]))
            inv = nav.update_lidar_beams(meas, lidar, omega_hat_b, est_ground_z=est_ground_z)
            active_beams_k = int(inv["active_count"])
            total_mahalanobis_rejects += int(inv["n_rejected"])
            if active_beams_k > 0:
                lidar_lock_steps += 1

        # Onboard HDA trigger strictly using ESTIMATED AGL (never true AGL!)
        agl_hat_k = float(nav.p[2] - est_ground_z)
        if hda_enabled and lidar_enabled and (not hda_triggered) and agl_hat_k <= prm.hda_trigger_agl_m:
            hda_triggered = True
            hda_trigger_t = t_cur
            pad_est_for_scan = np.array([nominal_pad_w[0], nominal_pad_w[1], est_ground_z], dtype=np.float64)
            hda_result = scanner.scan_and_select(
                p_true_w=plant.p,
                R_true_wb=plant.R,
                p_hat_w=nav.p,
                R_hat_wb=nav.R,
                pad_est_w=pad_est_for_scan,
                dem=dem_obj,
                lidar=lidar,
                rng=rng,
            )
            divert_offset_xy = hda_result["divert_offset_xy"].copy()
            divert_pad_est_w = hda_result["divert_pad_est_w"].copy()
            divert_pad_true_w = hda_result["divert_pad_true_w"].copy()
            divert_z_offset = float(divert_pad_est_w[2] - nominal_pad_w[2])
            est_ground_z = float(divert_pad_est_w[2])

        p_hat = nav.p.copy()
        v_hat = nav.v.copy()
        R_hat = nav.R.copy()
        w_hat = omega_hat_b.copy()

        # Post-hoc truth error tracking (never fed back!)
        e_att = _rot_err_deg(plant.R, R_hat)
        peak_att_err_deg = max(peak_att_err_deg, e_att)
        true_terrain_z = float(dem_obj.z_world(plant.p[0], plant.p[1]))
        true_agl_dem = float(plant.p[2] - true_terrain_z)

        # True DEM terrain contact override if landing on an elevated/lowered crater bench
        if (not plant.terminated) and true_agl_dem <= 0.0 and t_cur > 10.0:
            plant.p[2] = true_terrain_z
            plant.agl_m = 0.0
            plant.impact_speed_mps = float(np.linalg.norm(plant.v))
            plant.impact_tilt_deg = float(plant.tilt_true_deg)
            plant.terminated = True

        if record_history and (k % 10 == 0 or plant.terminated):
            hist_t.append(round(t_cur, 2))
            hist_px.append(round(float(plant.p[0] - nominal_pad_w[0]), 2))
            hist_py.append(round(float(plant.p[1] - nominal_pad_w[1]), 2))
            hist_pz.append(round(float(plant.p[2] - nominal_pad_w[2]), 2))
            hist_ex.append(round(float(p_hat[0] - nominal_pad_w[0]), 2))
            hist_ey.append(round(float(p_hat[1] - nominal_pad_w[1]), 2))
            hist_ez.append(round(float(p_hat[2] - nominal_pad_w[2]), 2))
            hist_att_err.append(round(e_att, 3))
            hist_tilt.append(round(float(plant.tilt_true_deg), 2))
            hist_tvc.append(round(float(plant.tvc_gimbal_deg), 2))
            hist_beams.append(active_beams_k)
            hist_agl.append(round(max(0.0, true_agl_dem), 1))
            hist_vel_err.append(round(float(np.linalg.norm(plant.v - v_hat)), 3))

        t_prev = t_cur
        if plant.terminated:
            break

    # Physical touchdown evaluation on ACTUAL ShackletonHazardDEM at true touchdown (x, y)
    td_xy = plant.p[:2].copy()
    td_local_x = float(td_xy[0] - dem_obj.pad_xy[0])
    td_local_y = float(td_xy[1] - dem_obj.pad_xy[1])
    td_slope_deg = float(dem_obj.slope_deg(td_local_x, td_local_y))
    td_rough_m = float(dem_obj.roughness(td_local_x, td_local_y, patch_radius_m=max(prm.footpad_radius_m * 1.4, 5.5)))
    hazard_strike = bool(
        dem_obj.is_hazard(
            td_local_x,
            td_local_y,
            max_slope_deg=prm.hazard_slope_deg,
            max_roughness_m=prm.hazard_roughness_m,
            footpad_radius_m=prm.footpad_radius_m,
        )
    )

    miss_from_nominal_m = float(math.hypot(td_xy[0] - nominal_pad_w[0], td_xy[1] - nominal_pad_w[1]))
    target_true_w = divert_pad_true_w if hda_triggered else nominal_pad_w
    miss_from_divert_m = float(math.hypot(td_xy[0] - target_true_w[0], td_xy[1] - target_true_w[1]))
    est_pos_err_m = float(np.linalg.norm(plant.p - p_hat))
    spd_td = float(plant.impact_speed_mps)
    tilt_td = float(plant.impact_tilt_deg)
    safe_touchdown = bool(
        (not hazard_strike)
        and (miss_from_divert_m <= prm.max_safe_divert_miss_m)
        and (spd_td <= prm.max_safe_speed_mps)
        and (tilt_td <= prm.max_safe_tilt_deg)
    )

    if safe_touchdown:
        outcome = "SAFE DIVERT TOUCHDOWN" if hda_triggered else "SAFE TOUCHDOWN"
    elif hazard_strike:
        outcome = "HAZARD STRIKE"
    elif tilt_td > 25.0:
        outcome = "TIP-OVER CRASH"
    elif spd_td > prm.max_safe_speed_mps * 2.0:
        outcome = "HARD IMPACT CRASH"
    else:
        outcome = "OFF-TARGET LANDING"

    dropout_pct = (
        100.0 * float(total_beam_dropouts) / float(total_beam_slots) if total_beam_slots > 0 else 0.0
    )

    result: dict[str, Any] = {
        "regime": regime,
        "dx_nom_m": round(td_local_x, 2),
        "dy_nom_m": round(td_local_y, 2),
        "dx_divert_m": round(float(td_xy[0] - target_true_w[0]), 2),
        "dy_divert_m": round(float(td_xy[1] - target_true_w[1]), 2),
        "miss_from_nominal_m": round(miss_from_nominal_m, 2),
        "miss_from_divert_m": round(miss_from_divert_m, 2),
        "divert_dist_m": round(float(np.linalg.norm(divert_offset_xy)), 2),
        "divert_pad_xy_m": [
            round(float(target_true_w[0] - dem_obj.pad_xy[0]), 2),
            round(float(target_true_w[1] - dem_obj.pad_xy[1]), 2),
        ],
        "est_pos_err_m": round(est_pos_err_m, 2),
        "impact_speed_mps": round(spd_td, 2),
        "impact_tilt_deg": round(tilt_td, 2),
        "peak_att_err_deg": round(peak_att_err_deg, 3),
        "touchdown_slope_deg": round(td_slope_deg, 2),
        "touchdown_roughness_m": round(td_rough_m, 3),
        "hazard_strike": hazard_strike,
        "safe_touchdown": safe_touchdown,
        "hda_triggered": hda_triggered,
        "hda_trigger_t_s": round(hda_trigger_t, 1) if math.isfinite(hda_trigger_t) else None,
        "beam_dropout_pct": round(dropout_pct, 2),
        "mahalanobis_rejects": int(total_mahalanobis_rejects),
        "lidar_lock_steps": int(lidar_lock_steps),
        "steps_run": int(steps_run),
        "t_end_s": round(t_prev, 1),
        "outcome": outcome,
    }
    if record_history:
        result["trajectory"] = {
            "t_s": hist_t,
            "x_m": hist_px,
            "y_m": hist_py,
            "z_m": hist_pz,
            "est_x_m": hist_ex,
            "est_y_m": hist_ey,
            "est_z_m": hist_ez,
            "att_err_deg": hist_att_err,
            "tilt_deg": hist_tilt,
            "tvc_deg": hist_tvc,
            "active_beams": hist_beams,
            "agl_m": hist_agl,
            "vel_err_mps": hist_vel_err,
        }
        result["hda_scan"] = hda_result
    return result


def run_lunar_lidar_hda_campaign(
    silicon_npz: str | Path = "/tmp/stage1_v5_booster_silicon_20shot.npz",
    n_shots: int = 20,
    regimes: list[str] | tuple[str, ...] | None = None,
    params: LunarLidarHDAParams | None = None,
    seed_base: int = 20260601,
    gyro_streams: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run paired multi-shot Lunar Darkness campaign across all 4 regimes."""
    t0 = time.perf_counter()
    prm = params if params is not None else LunarLidarHDAParams()
    tr = build_lunar_lander_truth(duration_s=240.0, fs_hz=10.0)
    dem = ShackletonHazardDEM(pad_pos=tr["pos_w"][-1])
    n_steps = len(tr["t"])

    reg_list = list(regimes) if regimes is not None else list(REGIME_CONFIGS.keys())
    regime_out: dict[str, Any] = {}
    total_steps = 0
    src_label = str(silicon_npz) if gyro_streams is None else "in_memory_streams"

    for r_idx, reg in enumerate(reg_list):
        cfg = REGIME_CONFIGS[reg]
        if gyro_streams is not None and reg in gyro_streams:
            streams = np.asarray(gyro_streams[reg], dtype=np.float64)[: int(n_shots)]
        elif gyro_streams is not None and cfg["npz_key"] in gyro_streams:
            streams = np.asarray(gyro_streams[cfg["npz_key"]], dtype=np.float64)[: int(n_shots)]
        else:
            streams, _ = _load_silicon_stream(silicon_npz, cfg["npz_key"], n_steps, n_shots=n_shots)

        shots: list[dict[str, Any]] = []
        sample_ep: dict[str, Any] | None = None
        for s_idx in range(streams.shape[0]):
            ep = run_lunar_lidar_hda_episode(
                regime=reg,
                gyro_res_dps=streams[s_idx],
                seed=seed_base + r_idx * 1000 + s_idx * 37,
                params=prm,
                truth=tr,
                dem=dem,
                record_history=(s_idx == 0),
            )
            total_steps += int(ep["steps_run"])
            if s_idx == 0:
                sample_ep = {
                    "trajectory": ep.pop("trajectory"),
                    "hda_scan": ep.pop("hda_scan"),
                    "outcome": ep["outcome"],
                    "divert_pad_xy_m": ep["divert_pad_xy_m"],
                }
            shots.append(ep)

        miss_div = np.array([s["miss_from_divert_m"] for s in shots], dtype=np.float64)
        miss_nom = np.array([s["miss_from_nominal_m"] for s in shots], dtype=np.float64)
        spds = np.array([s["impact_speed_mps"] for s in shots], dtype=np.float64)
        tilts = np.array([s["impact_tilt_deg"] for s in shots], dtype=np.float64)
        slopes = np.array([s["touchdown_slope_deg"] for s in shots], dtype=np.float64)
        roughs = np.array([s["touchdown_roughness_m"] for s in shots], dtype=np.float64)
        atts = np.array([s["peak_att_err_deg"] for s in shots], dtype=np.float64)
        drops = np.array([s["beam_dropout_pct"] for s in shots], dtype=np.float64)
        rejs = np.array([s["mahalanobis_rejects"] for s in shots], dtype=np.float64)
        n_ok = sum(1 for s in shots if s["safe_touchdown"])
        n_haz = sum(1 for s in shots if s["hazard_strike"])
        n_run = len(shots)

        regime_out[reg] = {
            "label": cfg["label"],
            "tier_key": cfg["tier_key"],
            "lidar_enabled": cfg["lidar_enabled"],
            "hda_enabled": cfg["hda_enabled"],
            "n_shots": n_run,
            "safe_count": n_ok,
            "safe_pct": round(100.0 * n_ok / max(n_run, 1), 1),
            "hazard_strike_count": n_haz,
            "cep50_divert_m": round(float(np.median(miss_div)), 2),
            "cep50_emp_m": round(float(np.median(miss_div)), 2),
            "cep50_nominal_m": round(float(np.median(miss_nom)), 2),
            "p95_miss_m": round(float(np.percentile(miss_div, 95)), 2),
            "max_miss_m": round(float(np.max(miss_div)), 2),
            "mean_impact_speed_mps": round(float(np.mean(spds)), 2),
            "mean_impact_tilt_deg": round(float(np.mean(tilts)), 2),
            "mean_touchdown_slope_deg": round(float(np.mean(slopes)), 2),
            "mean_touchdown_roughness_m": round(float(np.mean(roughs)), 3),
            "mean_peak_att_err_deg": round(float(np.mean(atts)), 3),
            "mean_beam_dropout_pct": round(float(np.mean(drops)), 2),
            "mean_mahalanobis_rejects": round(float(np.mean(rejs)), 2),
            "shots": shots,
            "sample": sample_ep,
        }

    wall_s = time.perf_counter() - t0
    return {
        "pillar": "pillar2_lunar_lidar_hda",
        "source": src_label,
        "anchor_lat_deg": prm.shackleton_lat_deg,
        "anchor_lon_deg": prm.shackleton_lon_deg,
        "g_lunar_mps2": prm.g_lunar_mps2,
        "n_shots_per_regime": int(n_shots),
        "total_steps": int(total_steps),
        "wall_time_s": round(wall_s, 3),
        "ms_per_step": round(1000.0 * wall_s / max(total_steps, 1), 4),
        "hda_map_truth": compute_hda_map_grid(
            dem,
            grid_half_m=prm.hda_grid_half_m,
            grid_step_m=prm.hda_grid_step_m,
            max_slope_deg=prm.hda_max_slope_deg,
            max_roughness_m=prm.hda_max_roughness_m,
            divert_cost_per_m=prm.hda_divert_cost_per_m,
        ),
        "regimes": regime_out,
    }
