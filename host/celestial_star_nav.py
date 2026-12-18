"""Tightly-Coupled Celestial + Inertial Navigation (Goldeye G-034 SWIR Star-Tracker <-> ESKF).

Models a realistic Allied Vision Goldeye G-034 InGaAs SWIR star tracker (160x160 ROI, 52 arcsec/px,
1.32 px optical PSF FWHM0, 32 fps 64-frame co-add) tightly coupled to the live ZUBoard 1CG 3-axis
gyro and 15-state SO(3) ESKF:
  - Live gyro rate residual / jitter blurs the co-added star PSF:
      FWHM_eff = sqrt(FWHM0^2 + (2.355 * sigma_jitter_px)^2)
  - Per-star SNR degrades as 1 / FWHM_eff (diluted peak energy over more read-noise pixels)
  - Stars below SNR = 5.0 drop out of the star-ID solution
  - When >= 3 stars lock, produces a 3-axis celestial attitude measurement R_star with dynamic
    Noise-Equivalent Angle (NEA_eff in arcsec) fed directly into the ESKF attitude update!
  - Under high gyro smear (e.g., Consumer MEMS or uncompensated shock), stars blur out and celestial
    lock drops -> proving why gyro stabilization and celestial aiding reinforce each other.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ARCSEC2RAD = math.pi / (180.0 * 3600.0)
RAD2ARCSEC = 1.0 / ARCSEC2RAD

# 16 representative SWIR H-band guide stars (Pleiades M45 core + wider Hipparcos asterism)
# (name, H_mag)
SWIR_STAR_CATALOG: tuple[tuple[str, float], ...] = (
    ("Alcyone", 2.9),
    ("Atlas", 3.6),
    ("Electra", 3.7),
    ("Maia", 3.9),
    ("Merope", 4.1),
    ("Taygeta", 4.3),
    ("Pleione", 5.0),
    ("Celaeno", 5.4),
    ("Sterope", 5.8),
    ("HIP 17588", 6.2),
    ("HIP 17489", 6.6),
    ("HIP 17692", 7.1),
    ("HIP 17851", 7.5),
    ("HIP 17316", 8.0),
    ("HIP 17900", 8.4),
    ("HIP 17401", 8.9),
)


class CelestialStarTracker:
    """Goldeye G-034 SWIR Star-Tracker measurement synthesizer for tightly-coupled ESKF aiding."""

    def __init__(
        self,
        pixel_scale_arcsec: float = 52.0,
        psf0_px: float = 1.32,
        n_coadd: int = 64,
        fps: float = 32.0,
        read_noise_adu: float = 11.5,
        seed: int = 452026,
    ) -> None:
        self.pixel_scale_arcsec = float(pixel_scale_arcsec)
        self.psf0_px = float(psf0_px)
        self.n_coadd = int(n_coadd)
        self.fps = float(fps)
        self.read_noise_adu = float(read_noise_adu)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.locked = False
        self.stars_tracked = 0
        self.fwhm_eff_px = self.psf0_px
        self.nea_cross_arcsec = 999.0
        self.nea_roll_arcsec = 999.0
        self.updates_applied = 0
        self.last_status = "STANDBY"

    def observe(
        self,
        R_true: np.ndarray,
        gyro_rate_rms_dps: float,
        slew_rate_dps: float = 0.0,
    ) -> dict[str, Any]:
        """Generate a tightly-coupled celestial attitude observation degraded by live gyro jitter."""
        # Exposure dwell = n_coadd / fps (2.0 s for 64 frames @ 32 fps)
        dwell_s = self.n_coadd / max(self.fps, 1.0)
        # Gyro stabilization residual over dwell (uncompensated bias/ARW jitter smears co-added stack)
        # Effective angular smear sigma (arcsec) during co-addition:
        #   - static residual rate error * 0.5 * dwell_s (uncompensated drift across 64-frame stack)
        #   - plus small residual tracking lag under extreme >90 dps fighter slews
        smear_arcsec = abs(float(gyro_rate_rms_dps)) * 3600.0 * (0.35 * dwell_s) + max(0.0, abs(float(slew_rate_dps)) - 45.0) * 1.4
        sigma_jit_px = smear_arcsec / self.pixel_scale_arcsec
        fwhm_eff = math.hypot(self.psf0_px, 2.355 * sigma_jit_px)
        self.fwhm_eff_px = fwhm_eff

        # Evaluate each catalog star SNR on Goldeye G-034 (flux ~ 10^(-0.4*(mag - 3.0)) * 5200 ADU/frame)
        # Peak SNR degrades linearly with PSF area broadening (fwhm_eff / psf0)^1.25
        blur_penalty = (fwhm_eff / self.psf0_px) ** 1.35
        sigma_bg_coadd = self.read_noise_adu * math.sqrt(self.n_coadd) * 1.15
        snrs: list[float] = []
        for _name, h_mag in SWIR_STAR_CATALOG:
            flux_tot = 5200.0 * self.n_coadd * (10.0 ** (-0.4 * (h_mag - 3.0)))
            snr = flux_tot / max(sigma_bg_coadd * 3.8 * blur_penalty, 1e-3)
            if snr >= 5.0:
                snrs.append(snr)

        self.stars_tracked = len(snrs)
        if self.stars_tracked < 3 or fwhm_eff > 14.0:
            self.locked = False
            self.nea_cross_arcsec = 999.0
            self.nea_roll_arcsec = 999.0
            self.last_status = "LOST LOCK (SMEAR)" if fwhm_eff > 6.0 else "INSUFFICIENT STARS"
            return {
                "locked": False,
                "R_meas": None,
                "sig_rad": None,
                "telemetry": self.telemetry(),
            }

        # Combined multi-star centroiding Noise-Equivalent Angle (1-sigma cross-boresight & roll)
        # Single-star centroid sigma_px ~= FWHM / (2.355 * SNR); combine inverse-variance across locked stars
        inv_var_px = sum((2.355 * s / max(fwhm_eff, 0.5)) ** 2 for s in snrs)
        sig_comb_px = 1.0 / math.sqrt(max(inv_var_px, 1e-9))
        # Floor at 0.015 px (~0.78 arcsec) for optical distortion / PRNU calibration limit
        nea_cross = max(0.85, sig_comb_px * self.pixel_scale_arcsec)
        nea_roll = nea_cross * 4.5

        self.locked = True
        self.nea_cross_arcsec = nea_cross
        self.nea_roll_arcsec = nea_roll
        self.updates_applied += 1
        self.last_status = "LOCKED (DIFFRACTION)" if fwhm_eff <= 2.2 else "LOCKED (DEGRADED)"

        sig_rad = np.array([nea_cross * ARCSEC2RAD, nea_cross * ARCSEC2RAD, nea_roll * ARCSEC2RAD], dtype=np.float64)
        noise_rv = self.rng.normal(0.0, sig_rad)
        R_meas = R_true @ Rotation.from_rotvec(noise_rv).as_matrix()
        return {
            "locked": True,
            "R_meas": R_meas,
            "sig_rad": sig_rad,
            "telemetry": self.telemetry(),
        }

    def telemetry(self) -> dict[str, Any]:
        return {
            "locked": bool(self.locked),
            "stars_tracked": int(self.stars_tracked),
            "fwhm_eff_px": round(float(self.fwhm_eff_px), 2),
            "nea_cross_arcsec": round(float(self.nea_cross_arcsec), 2) if self.locked else None,
            "nea_roll_arcsec": round(float(self.nea_roll_arcsec), 2) if self.locked else None,
            "updates_applied": int(self.updates_applied),
            "status": str(self.last_status),
        }
