"""Stage 2 Ku-Band Pulse-Doppler Radar Physics, Grid Profiles & Resource Budgets.

Split from ``model/radar_sim_model.py`` so physics constants, XCZU1CG grid
profiles, and target/echo dataclasses are independently importable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

# =============================================================================
# Constants & Hardware-vs-Canonical Grid Profiles
# =============================================================================
C_LIGHT_MPS: float = 299_792_458.0
DEFAULT_F0_HZ: float = 13.6e9
DEFAULT_PRF_HZ: float = 30_000.0
XCZU1CG_BRAM36K_COUNT: int = 108
XCZU1CG_BRAM_BITS: int = XCZU1CG_BRAM36K_COUNT * 36 * 1024  # 3,981,312 bits (~3.80 Mb)
XCZU1CG_DSP48E2_COUNT: int = 216

PRNG_DEFAULT_SEED: int = 0xACE1BEEF
_SALT_0: int = 0x00000000
_SALT_1: int = 0x9E3779B9
_SALT_2: int = 0x85EBCA6B
_SALT_3: int = 0xC2B2AE35
_SALT_CLUT: int = 0x51A7C107

# Quarter-wave cosine ROMs matching RTL bit-for-bit
# 1) sv_radar_echo_gen.sv: 1024-entry quarter-wave Q1.15 cosine (12-bit phase)
ECHO_COS_QW_Q15: np.ndarray = np.array(
    [int(round(32767.0 * math.cos(k * math.pi / 2048.0))) for k in range(1024)],
    dtype=np.int64,
)

# 2) sv_fft_radix2.sv: 257-entry quarter-wave Q1.15 cosine (10-bit phase)
FFT_COS_Q15: np.ndarray = np.array(
    [int(round(32767.0 * math.cos(math.pi * 0.5 * k / 256.0))) for k in range(257)],
    dtype=np.int64,
)


@dataclass(frozen=True)
class GridProfile:
    """Radar RDM grid dimensions and intended execution target."""

    name: str
    n_range: int
    m_pulses: int
    target_env: str
    notes: str = ""

    @property
    def total_cells(self) -> int:
        return self.n_range * self.m_pulses

    @property
    def corner_turn_bytes(self) -> int:
        """Double-buffered (ping-pong) complex Q1.15 corner-turn footprint in bytes."""
        return 2 * self.n_range * self.m_pulses * 4


CANONICAL_GRID = GridProfile(
    name="canonical_desktop",
    n_range=2048,
    m_pulses=1024,
    target_env="Desktop / LPDDR4",
    notes="16.0 MB ping-pong corner-turn exceeds XCZU1CG 3.8 Mb BRAM by ~33x.",
)

SILICON_GRID = GridProfile(
    name="xczu1cg_silicon",
    n_range=256,
    m_pulses=64,
    target_env="XCZU1CG PL Live Silicon",
    notes="Fits comfortably in ~44 DSP48E2 / ~42 BRAM36K on Avnet ZUBoard 1CG.",
)

SIM_GRID = GridProfile(
    name="cocotb_fast_sim",
    n_range=64,
    m_pulses=32,
    target_env="cocotb + Verilator",
    notes="Fast RTL regression preserving Ku-band physics, R2SDF & 0-LSB CFAR.",
)


@dataclass(frozen=True)
class RadarPhysics:
    """Ku-band Pulse-Doppler / FMCW radar physical parameters."""

    f0_hz: float = DEFAULT_F0_HZ
    prf_hz: float = DEFAULT_PRF_HZ
    c_light: float = C_LIGHT_MPS

    @property
    def wavelength_m(self) -> float:
        return self.c_light / self.f0_hz

    @property
    def pri_s(self) -> float:
        return 1.0 / self.prf_hz

    @property
    def r_unamb_m(self) -> float:
        return self.c_light * self.pri_s / 2.0

    @property
    def v_unamb_span_mps(self) -> float:
        """Total unambiguous radial velocity span ([-v_max, +v_max))."""
        return self.wavelength_m * self.prf_hz / 2.0

    @property
    def v_max_mps(self) -> float:
        return self.v_unamb_span_mps / 2.0

    def cpi_duration_s(self, m_pulses: int) -> float:
        return float(m_pulses) * self.pri_s

    def range_bin_m(self, n_range: int) -> float:
        return self.r_unamb_m / float(n_range)

    def doppler_bin_hz(self, m_pulses: int) -> float:
        return self.prf_hz / float(m_pulses)

    def vel_bin_mps(self, m_pulses: int) -> float:
        return self.doppler_bin_hz(m_pulses) * self.wavelength_m / 2.0

    def range_m_to_bin(self, range_m: float, n_range: int) -> float:
        return (range_m / self.r_unamb_m) * float(n_range)

    def bin_to_range_m(self, range_bin: float, n_range: int) -> float:
        return (float(range_bin) / float(n_range)) * self.r_unamb_m

    def doppler_bin_to_signed(self, doppler_bin: float, m_pulses: int) -> float:
        """Wrap unsigned FFT Doppler bin [0, M) into signed [-M/2, M/2)."""
        d = float(doppler_bin) % float(m_pulses)
        if d >= 0.5 * m_pulses:
            d -= float(m_pulses)
        return d

    def doppler_bin_to_hz(self, doppler_bin: float, m_pulses: int) -> float:
        return self.doppler_bin_to_signed(doppler_bin, m_pulses) * self.doppler_bin_hz(m_pulses)

    def doppler_bin_to_vel_mps(self, doppler_bin: float, m_pulses: int) -> float:
        """Radial velocity v_r = dR/dt = -f_d * lambda / 2 (inbound < 0, outbound > 0)."""
        return -self.doppler_bin_to_hz(doppler_bin, m_pulses) * self.wavelength_m / 2.0

    def vel_mps_to_doppler_bin(self, vel_mps: float, m_pulses: int) -> float:
        """Convert radial velocity v_r (m/s) to unsigned FFT bin in [0, M)."""
        fd_hz = -2.0 * vel_mps / self.wavelength_m
        return (fd_hz / self.doppler_bin_hz(m_pulses)) % float(m_pulses)

    @staticmethod
    def bin_to_phase_inc_u32(bin_idx: float, n_points: int) -> int:
        """Convert FFT bin index (integer or fractional) to 32-bit phase increment."""
        turns = float(bin_idx) / float(n_points)
        return int(round(turns * (1 << 32))) & 0xFFFFFFFF


def grid_resource_budget(
    n_range: int,
    m_pulses: int,
    physics: RadarPhysics | None = None,
) -> dict[str, Any]:
    """Compute corner-turn memory, XCZU1CG BRAM ratio, and physical bin resolution."""
    phys = physics or RadarPhysics()
    ct_bytes = 2 * n_range * m_pulses * 4
    ct_bits = ct_bytes * 8
    ct_bram36k = math.ceil(ct_bits / (36 * 1024))
    return {
        "n_range": n_range,
        "m_pulses": m_pulses,
        "cells": n_range * m_pulses,
        "corner_turn_bytes": ct_bytes,
        "corner_turn_mb": ct_bytes / (1024.0 * 1024.0),
        "corner_turn_bram36k_min": ct_bram36k,
        "xczu1cg_bram36k_capacity": XCZU1CG_BRAM36K_COUNT,
        "corner_turn_vs_xczu1cg_ratio": ct_bits / float(XCZU1CG_BRAM_BITS),
        "fits_xczu1cg_bram": ct_bram36k <= XCZU1CG_BRAM36K_COUNT,
        "range_bin_m": phys.range_bin_m(n_range),
        "doppler_bin_hz": phys.doppler_bin_hz(m_pulses),
        "vel_bin_mps": phys.vel_bin_mps(m_pulses),
        "cpi_duration_ms": phys.cpi_duration_s(m_pulses) * 1e3,
    }


# =============================================================================
# Bit-Exact Echo Generator Reference (0-LSB twin of rtl/radar_rf/sv_radar_echo_gen.sv)
# =============================================================================
@dataclass
class TargetSpec:
    """Radar point-target specification for echo synthesis."""

    range_bin: float
    doppler_bin: float
    amp_q15: int
    enable: bool = True
    name: str = ""

    @classmethod
    def from_physical(
        cls,
        range_m: float,
        vel_mps: float,
        amp_norm: float,
        n_range: int,
        m_pulses: int,
        physics: RadarPhysics | None = None,
        enable: bool = True,
        name: str = "",
    ) -> "TargetSpec":
        phys = physics or RadarPhysics()
        r_bin = phys.range_m_to_bin(range_m, n_range)
        d_bin = phys.vel_mps_to_doppler_bin(vel_mps, m_pulses)
        amp_q = max(0, min(32767, int(round(amp_norm * 32767.0))))
        return cls(range_bin=r_bin, doppler_bin=d_bin, amp_q15=amp_q, enable=enable, name=name)


@dataclass
class RadarEchoConfig:
    """Configuration matching sv_radar_echo_gen.sv runtime inputs."""

    n_range: int = SILICON_GRID.n_range
    m_pulses: int = SILICON_GRID.m_pulses
    n_targets: int = 4
    noise_amp: int = 0
    noise_shift: int = 0
    clutter_amp: int = 0
    prng_seed: int = PRNG_DEFAULT_SEED
    physics: RadarPhysics = field(default_factory=RadarPhysics)


@dataclass
class EchoGenState:
    """Persistent PRNG & phase state across continuous CPIs."""

    rng: list[int]
    pulse_phase: list[int]

