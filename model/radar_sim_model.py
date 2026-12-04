"""Stage 2 FMCW / Pulse-Doppler Fixed-Point Radar Golden Model (ZUBoard 1CG).

Provides bit-exact Python reference implementations paired with the Stage 2
SystemVerilog RTL in ``rtl/radar_rf/``:

  1. ``sv_radar_echo_gen.sv``   <-> ``generate_echo_cpi_int16`` (0-LSB bit-exact)
  2. ``sv_fft_radix2.sv``       <-> ``r2sdf_fft_fixed_1d``      (0-LSB bit-exact)
  3. ``sv_bram_corner_turn.sv`` <-> transpose (M, N) -> (N, M)  (Row=Range, Col=Doppler)
  4. ``sv_ca_cfar_2d.sv``       <-> ``ca_cfar_2d_int``          (0-LSB bit-exact)
  5. Sub-bin parabolic peak interpolation + GNN association + M-of-N Track
     Manager + Constant-Velocity Kalman / Alpha-Beta tracker (supporting
     multi-target crossing trajectories).

Hardware-vs-Canonical Grid Scaling
----------------------------------
Radar RDM canonical desktop simulations use ``2048 x 1024`` (2,097,152 complex
Q1.15 cells). Double-buffering that grid in a ping-pong BRAM corner-turn
requires ``2 * 2048 * 1024 * 4 B = 16.0 MB`` (``134.2 Mb``), which exceeds the
AMD Zynq UltraScale+ XCZU1CG's total on-chip Block RAM capacity (``3.8 Mb`` /
``108 x BRAM36K`` = ``0.486 MB``) by **33x** (``32.9x`` in bytes, ``34.5x`` in
36 Kb tiles).

Accordingly, Stage 2 operates across three matched grid profiles that preserve
identical Ku-band physics (``f0 = 13.6 GHz``, ``PRF = 30 kHz``,
``R_unamb = 4.997 km``, ``v_unamb = +/-165.33 m/s``), R2SDF fixed-point
arithmetic, and 0-LSB 2D CA-CFAR invariants:

  - ``CANONICAL_GRID`` (``2048 x 1024``): Desktop / LPDDR4-backed reference grid.
  - ``SILICON_GRID``   (``256 x 64``):    XCZU1CG PL live silicon grid (~44 DSP48E2,
                                          ~42 BRAM36K including echo gen, R2SDF
                                          Range/Doppler FFTs, ping-pong corner-turn,
                                          2D CA-CFAR, and INT8 tracker/DMA infra).
  - ``SIM_GRID``       (``64 x 32``):     Fast cocotb + Verilator regression grid.

RDM Axis Orientation Invariant
------------------------------
Every 2D Range-Doppler Map array returned by this module is indexed as
``rdm[range_idx, doppler_idx]`` (shape ``(N_RANGE, M_PULSES)``) so that when
plotted, **Y = Range** (ascending bottom-to-top) and **X = Doppler**.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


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


def _xorshift32(s: int) -> int:
    x = s & 0xFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


def _safe_seed(base_s: int, salt: int) -> int:
    v = (base_s ^ salt) & 0xFFFFFFFF
    return (salt | 1) if v == 0 else v


def _s12(val: int) -> int:
    v = val & 0xFFF
    return v - 0x1000 if (v & 0x800) else v


def init_echo_state(
    n_targets: int = 4,
    prng_seed: int = PRNG_DEFAULT_SEED,
) -> EchoGenState:
    """Initialize PRNG lanes and phase accumulators identically to sv_radar_echo_gen reset."""
    eff_seed = PRNG_DEFAULT_SEED if (prng_seed & 0xFFFFFFFF) == 0 else (prng_seed & 0xFFFFFFFF)
    return EchoGenState(
        rng=[
            _safe_seed(eff_seed, _SALT_0),
            _safe_seed(eff_seed, _SALT_1),
            _safe_seed(eff_seed, _SALT_2),
            _safe_seed(eff_seed, _SALT_3),
        ],
        pulse_phase=[0] * n_targets,
    )


def noise_amp_for_complex_sigma(sigma_norm: float, noise_shift: int = 0) -> int:
    """Compute sv_radar_echo_gen noise_amp for desired normalized complex AWGN std.

    In sv_radar_echo_gen, 4-draw 12-bit CLT noise has per-axis std:
        sigma_I_lsb = noise_amp / (sqrt(3) * 2^noise_shift)
        sigma_c_lsb = sqrt(2/3) * noise_amp / 2^noise_shift
    """
    sigma_c_lsb = sigma_norm * 32767.0
    amp = int(round(sigma_c_lsb * math.sqrt(1.5) * (1 << noise_shift)))
    return max(0, min(65535, amp))


def generate_echo_cpi_int16(
    cfg: RadarEchoConfig,
    targets: list[TargetSpec],
    state: EchoGenState | None = None,
    return_state: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, EchoGenState]:
    """Generate one CPI of Q1.15 baseband I/Q samples bit-exact to sv_radar_echo_gen.sv.

    Returns:
        (iq_i, iq_q) each int16 of shape ``(cfg.m_pulses, cfg.n_range)``
        (and updated ``EchoGenState`` if ``return_state=True``).
    """
    m = cfg.m_pulses
    n = cfg.n_range
    n_tgt = cfg.n_targets
    if len(targets) > n_tgt:
        raise ValueError(f"len(targets)={len(targets)} exceeds cfg.n_targets={n_tgt}")

    eff_seed = PRNG_DEFAULT_SEED if (cfg.prng_seed & 0xFFFFFFFF) == 0 else (cfg.prng_seed & 0xFFFFFFFF)
    if state is None:
        st = init_echo_state(n_targets=n_tgt, prng_seed=eff_seed)
    else:
        st = EchoGenState(rng=list(state.rng), pulse_phase=list(state.pulse_phase))

    # 1) Multi-target synthesis (exact 32-bit phase acc + 1024-entry quarter-wave ROM)
    acc_i = np.zeros((m, n), dtype=np.int64)
    acc_q = np.zeros((m, n), dtype=np.int64)

    p_grid = np.arange(m, dtype=np.uint64)[:, None]
    n_grid = np.arange(n, dtype=np.uint64)[None, :]

    for t_idx in range(n_tgt):
        if t_idx >= len(targets):
            continue
        tgt = targets[t_idx]
        phase_r = RadarPhysics.bin_to_phase_inc_u32(tgt.range_bin, n)
        phase_d = RadarPhysics.bin_to_phase_inc_u32(tgt.doppler_bin, m)
        base_p = int(st.pulse_phase[t_idx]) & 0xFFFFFFFF

        if tgt.enable and tgt.amp_q15 > 0:
            amp = int(tgt.amp_q15) & 0xFFFF
            ph = (base_p + p_grid * phase_d + n_grid * phase_r) & 0xFFFFFFFF
            ph12 = (ph >> 20).astype(np.int64)
            quad = (ph12 >> 10) & 3
            idx = ph12 & 0x3FF
            sin_addr = np.where(idx == 0, 0, (1024 - idx) & 0x3FF)

            c0 = ECHO_COS_QW_Q15[idx]
            s0 = np.where(idx == 0, 0, ECHO_COS_QW_Q15[sin_addr])

            cos_q = np.where(
                quad == 0, c0, np.where(quad == 1, -s0, np.where(quad == 2, -c0, s0))
            )
            sin_q = np.where(
                quad == 0, s0, np.where(quad == 1, c0, np.where(quad == 2, -s0, -c0))
            )

            t_i = (cos_q * amp + 16384) >> 15
            t_q = (sin_q * amp + 16384) >> 15
            acc_i += t_i
            acc_q += t_q

        # Advance slow-time phase state for continuous multi-CPI mode
        st.pulse_phase[t_idx] = (base_p + m * phase_d) & 0xFFFFFFFF

    # 2) 4-lane xorshift32 CLT complex AWGN (always steps PRNG even if noise_amp == 0)
    r0, r1, r2, r3 = st.rng
    total = m * n
    noise_amp = int(cfg.noise_amp) & 0xFFFF
    noise_shift = int(cfg.noise_shift) & 0xF

    if noise_amp > 0:
        g_i = np.empty(total, dtype=np.int64)
        g_q = np.empty(total, dtype=np.int64)
        for k in range(total):
            gi = (
                _s12(r0 & 0xFFF)
                + _s12(r1 & 0xFFF)
                + _s12(r2 & 0xFFF)
                + _s12(r3 & 0xFFF)
                + 2
            )
            gq = (
                _s12((r0 >> 12) & 0xFFF)
                + _s12((r1 >> 12) & 0xFFF)
                + _s12((r2 >> 12) & 0xFFF)
                + _s12((r3 >> 12) & 0xFFF)
                + 2
            )
            g_i[k] = gi
            g_q[k] = gq
            r0 = _xorshift32(r0)
            r1 = _xorshift32(r1)
            r2 = _xorshift32(r2)
            r3 = _xorshift32(r3)
        n_i = ((g_i * noise_amp + 2048) >> 12) >> noise_shift
        n_q = ((g_q * noise_amp + 2048) >> 12) >> noise_shift
        acc_i += n_i.reshape(m, n)
        acc_q += n_q.reshape(m, n)
    else:
        for _ in range(total):
            r0 = _xorshift32(r0)
            r1 = _xorshift32(r1)
            r2 = _xorshift32(r2)
            r3 = _xorshift32(r3)
    st.rng = [r0, r1, r2, r3]

    # 3) Zero-Doppler stationary clutter (range-indexed, identical across all pulses)
    clutter_amp = int(cfg.clutter_amp) & 0xFFFF
    if clutter_amp > 0:
        clut_rng = _safe_seed(eff_seed, _SALT_CLUT)
        clut_i_row = np.empty(n, dtype=np.int64)
        clut_q_row = np.empty(n, dtype=np.int64)
        for k in range(n):
            ci = _s12((clut_rng >> 4) & 0xFFF)
            cq = _s12((clut_rng >> 16) & 0xFFF)
            clut_i_row[k] = (ci * clutter_amp + 1024) >> 11
            clut_q_row[k] = (cq * clutter_amp + 1024) >> 11
            clut_rng = _xorshift32(clut_rng)
        acc_i += clut_i_row[None, :]
        acc_q += clut_q_row[None, :]

    # 4) Saturate to signed Q1.15
    iq_i = np.clip(acc_i, -32768, 32767).astype(np.int16)
    iq_q = np.clip(acc_q, -32768, 32767).astype(np.int16)
    if return_state:
        return iq_i, iq_q, st
    return iq_i, iq_q


def pack_iq_axis(iq_i: np.ndarray, iq_q: np.ndarray) -> np.ndarray:
    """Pack int16 (I, Q) arrays into uint32 AXI4-Stream words ``{Q[15:0], I[15:0]}``."""
    i_u = iq_i.astype(np.uint16).astype(np.uint32)
    q_u = iq_q.astype(np.uint16).astype(np.uint32)
    return (q_u << 16) | i_u


# =============================================================================
# Bit-Exact Fixed-Point R2SDF FFT & 2D RDM + CA-CFAR Reference
# =============================================================================
def _fft_cos_full_q15(a: np.ndarray) -> np.ndarray:
    a10 = a & 1023
    lo = a10 & 255
    return np.where(
        a10 < 256,
        FFT_COS_Q15[lo],
        np.where(
            a10 < 512,
            -FFT_COS_Q15[256 - lo],
            np.where(a10 < 768, -FFT_COS_Q15[lo], FFT_COS_Q15[256 - lo]),
        ),
    )


def _fft_sin_half_q15(a: np.ndarray) -> np.ndarray:
    a9 = a & 511
    return np.where(a9 < 256, FFT_COS_Q15[256 - a9], FFT_COS_Q15[a9 - 256])


def _bitrev_indices(n_fft: int) -> np.ndarray:
    log2_n = int(round(math.log2(n_fft)))
    idx = np.arange(n_fft, dtype=np.int64)
    rev = np.zeros_like(idx)
    for b in range(log2_n):
        rev = (rev << 1) | ((idx >> b) & 1)
    return rev


def r2sdf_fft_fixed_1d(
    iq_i: np.ndarray,
    iq_q: np.ndarray,
    win_en: bool = False,
    guard_w: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact vectorized Python twin of ``rtl/radar_rf/sv_fft_radix2.sv``.

    Operates along the last axis of ``(iq_i, iq_q)`` (length N_FFT in [8..1024],
    power of 2). Returns ``(out_i, out_q)`` as int16 arrays of the same shape.
    """
    xi = np.asarray(iq_i, dtype=np.int64)
    xq = np.asarray(iq_q, dtype=np.int64)
    n_fft = xi.shape[-1]
    if n_fft < 8 or n_fft > 1024 or (n_fft & (n_fft - 1)) != 0:
        raise ValueError(f"N_FFT ({n_fft}) must be a power of 2 in [8..1024]")

    log2_n = int(round(math.log2(n_fft)))
    lut_stride = 1024 // n_fft
    int_w = 16 + guard_w
    int_max = (1 << (int_w - 1)) - 1
    int_min = -(1 << (int_w - 1))

    # Optional periodic Hann window front-end
    if win_en:
        n_idx = np.arange(n_fft, dtype=np.int64)
        hann_ang = (n_idx * lut_stride) & 1023
        hann_cos = _fft_cos_full_q15(hann_ang)
        hann_w = (32767 - hann_cos) >> 1
        wi = (xi * hann_w + 16384) >> 15
        wq = (xq * hann_w + 16384) >> 15
        bi = wi << guard_w
        bq = wq << guard_w
    else:
        bi = xi << guard_w
        bq = xq << guard_w

    # LOG2_N cascaded DIF stages
    for s in range(log2_n):
        d = n_fft >> (s + 1)
        shape_orig = bi.shape
        bi_v = bi.reshape(*shape_orig[:-1], -1, 2, d)
        bq_v = bq.reshape(*shape_orig[:-1], -1, 2, d)

        a_i = bi_v[..., 0, :]
        b_i = bi_v[..., 1, :]
        a_q = bq_v[..., 0, :]
        b_q = bq_v[..., 1, :]

        sum_i = np.clip((a_i + b_i + 1) >> 1, int_min, int_max)
        sum_q = np.clip((a_q + b_q + 1) >> 1, int_min, int_max)
        diff_i = np.clip((a_i - b_i + 1) >> 1, int_min, int_max)
        diff_q = np.clip((a_q - b_q + 1) >> 1, int_min, int_max)

        if s == log2_n - 1:
            tw_i_out = diff_i
            tw_q_out = diff_q
        elif s == log2_n - 2:
            # d == 2: k_sub=0 -> *1, k_sub=1 -> *(-j) = (q, -i)
            tw_i_out = np.empty_like(diff_i)
            tw_q_out = np.empty_like(diff_q)
            tw_i_out[..., 0] = diff_i[..., 0]
            tw_q_out[..., 0] = diff_q[..., 0]
            tw_i_out[..., 1] = diff_q[..., 1]
            tw_q_out[..., 1] = np.clip(-diff_i[..., 1], int_min, int_max)
        else:
            k_sub = np.arange(d, dtype=np.int64)
            tw_ang = (k_sub * (lut_stride << s)) & 511
            tw_r = _fft_cos_full_q15(tw_ang)
            tw_i = -_fft_sin_half_q15(tw_ang)
            p1 = (diff_i + diff_q) * tw_r
            p2 = diff_q * (tw_r + tw_i)
            p3 = diff_i * (tw_i - tw_r)
            tw_i_out = (p1 - p2 + 16384) >> 15
            tw_q_out = (p1 + p3 + 16384) >> 15

        bi = np.stack([sum_i, tw_i_out], axis=-2).reshape(shape_orig)
        bq = np.stack([sum_q, tw_q_out], axis=-2).reshape(shape_orig)

    # Bit-reversal reorder + output rounding/saturation
    rev = _bitrev_indices(n_fft)
    bi_ord = np.take(bi, rev, axis=-1)
    bq_ord = np.take(bq, rev, axis=-1)

    if guard_w > 0:
        half = 1 << (guard_w - 1)
        out_i = np.clip((bi_ord + half) >> guard_w, -32768, 32767).astype(np.int16)
        out_q = np.clip((bq_ord + half) >> guard_w, -32768, 32767).astype(np.int16)
    else:
        out_i = np.clip(bi_ord, -32768, 32767).astype(np.int16)
        out_q = np.clip(bq_ord, -32768, 32767).astype(np.int16)
    return out_i, out_q


def ca_cfar_2d_int(
    rdm_power: np.ndarray,
    alpha_q8: int,
    g_r: int = 1,
    g_d: int = 1,
    t_r: int = 3,
    t_d: int = 2,
    nms_en: bool = True,
    cfar_mode: int = 0,
) -> list[dict[str, int]]:
    """Bit-exact integer 2D CA-CFAR + 3x3 NMS matching ``rtl/radar_rf/sv_ca_cfar_2d.sv``.

    Args:
        rdm_power: Integer power array of shape ``(N_RANGE, M_PULSES)``
            (Y = Range, X = Doppler).
        alpha_q8: Unsigned Q8.8 CFAR threshold multiplier (e.g., ``14.0 * 256 = 3584``).
    Returns:
        Detection dicts in exact RTL emission order.
    """
    pow_arr = np.asarray(rdm_power, dtype=np.int64)
    n_range, m_pulses = pow_arr.shape
    h_r = g_r + t_r
    h_d = g_d + t_d
    win_r = 2 * h_r + 1
    win_d = 2 * h_d + 1
    n_ref = win_r * win_d - (2 * g_r + 1) * (2 * g_d + 1)
    inv_n_ref_q16 = (65536 + (n_ref // 2)) // n_ref

    # Vectorized exact integer sliding window sums (periodic in Doppler, valid in Range)
    pad_d = np.pad(pow_arr, ((0, 0), (h_d, h_d)), mode="wrap")
    # 2D integral image over (N_RANGE, M_PULSES + 2*h_d)
    cs = np.zeros((n_range + 1, m_pulses + 2 * h_d + 1), dtype=np.int64)
    cs[1:, 1:] = np.cumsum(np.cumsum(pad_d, axis=0), axis=1)

    r_idx = np.arange(h_r, n_range - h_r)
    d_idx = np.arange(m_pulses) + h_d

    def box_sum(hr: int, hd: int) -> np.ndarray:
        r0 = r_idx[:, None] - hr
        r1 = r_idx[:, None] + hr + 1
        d0 = d_idx[None, :] - hd
        d1 = d_idx[None, :] + hd + 1
        return cs[r1, d1] - cs[r0, d1] - cs[r1, d0] + cs[r0, d0]

    outer_sum = box_sum(h_r, h_d)
    guard_sum = box_sum(g_r, g_d)
    s_ca = outer_sum - guard_sum

    if int(cfar_mode) == 0:
        sum_train = s_ca
    else:
        # Exact 3-sector split matching sv_ca_cfar_2d.sv (0 BRAM, 0 DSP):
        #   s_neg: d in [d-h_d .. d-g_d-1], all WIN_R range bins (18 cells)
        #   s_pos: d in [d+g_d+1 .. d+h_d], all WIN_R range bins (18 cells)
        #   s_mid: s_ca - s_neg - s_pos (same-Doppler range wings, 18 cells)
        r0 = r_idx[:, None] - h_r
        r1 = r_idx[:, None] + h_r + 1
        d_neg0 = d_idx[None, :] - h_d
        d_neg1 = d_idx[None, :] - g_d
        d_pos0 = d_idx[None, :] + g_d + 1
        d_pos1 = d_idx[None, :] + h_d + 1
        s_neg = cs[r1, d_neg1] - cs[r0, d_neg1] - cs[r1, d_neg0] + cs[r0, d_neg0]
        s_pos = cs[r1, d_pos1] - cs[r0, d_pos1] - cs[r1, d_pos0] + cs[r0, d_pos0]
        s_mid = s_ca - s_neg - s_pos
        s_max = np.maximum(np.maximum(s_neg, s_mid), s_pos)
        s_min = np.minimum(np.minimum(s_neg, s_mid), s_pos)
        if int(cfar_mode) == 1:
            sum_train = 3 * s_max  # GO-CFAR
        elif int(cfar_mode) == 2:
            sum_train = 3 * s_min  # SO-CFAR
        else:
            sum_train = 3 * (s_ca - s_max - s_min)  # OS-MED-CFAR (3-sector median)

    cut = pow_arr[h_r : n_range - h_r, :]
    cfar_hit = ((cut * n_ref) << 8) > (sum_train * int(alpha_q8))

    if nms_en:
        p_prev_d = np.roll(pow_arr, 1, axis=1)
        p_next_d = np.roll(pow_arr, -1, axis=1)
        rs = slice(h_r, n_range - h_r)
        rm = slice(h_r - 1, n_range - h_r - 1)
        rp = slice(h_r + 1, n_range - h_r + 1)
        is_max = (
            (cut > p_prev_d[rm, :])
            & (cut > pow_arr[rm, :])
            & (cut > p_next_d[rm, :])
            & (cut > p_prev_d[rs, :])
            & (cut >= p_next_d[rs, :])
            & (cut >= p_prev_d[rp, :])
            & (cut >= pow_arr[rp, :])
            & (cut >= p_next_d[rp, :])
        )
        mask = cfar_hit & is_max
    else:
        mask = cfar_hit

    dets: list[dict[str, int]] = []
    hit_rows, hit_cols = np.nonzero(mask)
    for rr, dd in zip(hit_rows.tolist(), hit_cols.tolist()):
        r_abs = rr + h_r
        s_tr = int(sum_train[rr, dd])
        noise_est = ((s_tr * inv_n_ref_q16) + 32768) >> 16
        dets.append(
            {
                "range_bin": r_abs,
                "doppler_bin": dd,
                "cut_power": int(pow_arr[r_abs, dd]),
                "noise_est": int(noise_est),
            }
        )
    return dets


@dataclass
class RDMPipelineResult:
    """Output bundle from the fixed-point Stage 2 Radar RDM + CA-CFAR pipeline."""

    rdm_i: np.ndarray        # int16 (N_RANGE, M_PULSES)
    rdm_q: np.ndarray        # int16 (N_RANGE, M_PULSES)
    rdm_power: np.ndarray    # int64 (N_RANGE, M_PULSES) = I^2 + Q^2
    detections: list[dict[str, int]]

    @property
    def rdm_complex(self) -> np.ndarray:
        return self.rdm_i.astype(np.float64) + 1j * self.rdm_q.astype(np.float64)


def mti_3pulse_fixed(
    ct_i: np.ndarray,
    ct_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact integer 3-pulse binomial MTI canceller matching ``sv_radar_rdm_cfar_top.sv``.

    Input shape is ``(N_RANGE, M_PULSES)`` (post corner-turn, slow-time along axis=1).
    ``y[:, 0] = 0``, ``y[:, 1] = 0`` (zero startup transient on stationary clutter),
    ``y[:, m] = sat16((x[:, m] - 2*x[:, m-1] + x[:, m-2] + 2) >> 2)`` for ``m >= 2``.
    """
    xi = np.asarray(ct_i, dtype=np.int64)
    xq = np.asarray(ct_q, dtype=np.int64)
    yi = np.zeros_like(xi, dtype=np.int16)
    yq = np.zeros_like(xq, dtype=np.int16)
    if xi.shape[1] > 2:
        diff_i = xi[:, 2:] - 2 * xi[:, 1:-1] + xi[:, :-2]
        diff_q = xq[:, 2:] - 2 * xq[:, 1:-1] + xq[:, :-2]
        yi[:, 2:] = np.clip((diff_i + 2) >> 2, -32768, 32767).astype(np.int16)
        yq[:, 2:] = np.clip((diff_q + 2) >> 2, -32768, 32767).astype(np.int16)
    return yi, yq


def run_rdm_pipeline_fixed(
    iq_i: np.ndarray,
    iq_q: np.ndarray,
    win_range_en: bool = False,
    win_doppler_en: bool = False,
    alpha_q8: int = 3584,
    g_r: int = 1,
    g_d: int = 1,
    t_r: int = 3,
    t_d: int = 2,
    nms_en: bool = True,
    guard_w: int = 2,
    mti_en: bool = False,
    cfar_mode: int = 0,
) -> RDMPipelineResult:
    """Execute full Stage 2 fixed-point pipeline matching ``sv_radar_rdm_cfar_top.sv``.

    Input ``iq_i``, ``iq_q`` have shape ``(M_PULSES, N_RANGE)``.
    Output RDM has canonical orientation ``(N_RANGE, M_PULSES)`` (Y = Range, X = Doppler).
    """
    # Stage 1: Range FFT (fast-time axis, last axis of (M_PULSES, N_RANGE))
    rfft_i, rfft_q = r2sdf_fft_fixed_1d(iq_i, iq_q, win_en=win_range_en, guard_w=guard_w)

    # Stage 2: Corner-Turn transpose -> (N_RANGE, M_PULSES)
    ct_i = np.ascontiguousarray(rfft_i.T)
    ct_q = np.ascontiguousarray(rfft_q.T)

    # Stage 2.5: Optional Pre-FFT 3-Pulse Binomial MTI Canceller
    if mti_en:
        ct_i, ct_q = mti_3pulse_fixed(ct_i, ct_q)

    # Stage 3: Doppler FFT (slow-time axis, last axis of (N_RANGE, M_PULSES))
    dfft_i, dfft_q = r2sdf_fft_fixed_1d(ct_i, ct_q, win_en=win_doppler_en, guard_w=guard_w)

    # Stage 4: Exact integer Mag^2 = I^2 + Q^2
    rdm_power = dfft_i.astype(np.int64) ** 2 + dfft_q.astype(np.int64) ** 2

    # Stage 5: Bit-exact integer 2D CA-CFAR + 3x3 NMS
    dets = ca_cfar_2d_int(
        rdm_power,
        alpha_q8=alpha_q8,
        g_r=g_r,
        g_d=g_d,
        t_r=t_r,
        t_d=t_d,
        nms_en=nms_en,
        cfar_mode=cfar_mode,
    )
    return RDMPipelineResult(rdm_i=dfft_i, rdm_q=dfft_q, rdm_power=rdm_power, detections=dets)


def run_rdm_float(
    iq_i: np.ndarray,
    iq_q: np.ndarray,
    win_range_en: bool = False,
    win_doppler_en: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Float64 2D FFT reference returning ``(rdm_complex, rdm_power)`` of shape ``(N_RANGE, M_PULSES)``."""
    iq = iq_i.astype(np.float64) + 1j * iq_q.astype(np.float64)
    m_pulses, n_range = iq.shape
    if win_range_en:
        w_r = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_range) / n_range))
        iq = iq * w_r[None, :]
    rfft = np.fft.fft(iq, axis=1) / float(n_range)
    ct = rfft.T  # (N_RANGE, M_PULSES)
    if win_doppler_en:
        w_d = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(m_pulses) / m_pulses))
        ct = ct * w_d[None, :]
    rdm_c = np.fft.fft(ct, axis=1) / float(m_pulses)
    return rdm_c, np.abs(rdm_c) ** 2


# =============================================================================
# Signal Quality Metrics (SQNR, SFDR, Peak SNR)
# =============================================================================
def compute_sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    sig_pow = float(np.sum(np.abs(ref) ** 2))
    err_pow = float(np.sum(np.abs(test - ref) ** 2))
    if err_pow <= 0.0:
        return 120.0
    if sig_pow <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig_pow / err_pow)


def compute_sfdr_dbc(
    rdm_power: np.ndarray,
    signal_coords: list[tuple[int, int]] | None = None,
    guard_r: int = 2,
    guard_d: int = 2,
) -> float:
    """Compute 2D Spurious-Free Dynamic Range (dBc) relative to strongest peak."""
    p = np.asarray(rdm_power, dtype=np.float64)
    n_r, m_d = p.shape
    peak_val = float(np.max(p))
    if peak_val <= 0.0:
        return 0.0

    mask = np.ones((n_r, m_d), dtype=bool)
    coords = signal_coords
    if coords is None:
        pk_r, pk_d = np.unravel_index(int(np.argmax(p)), p.shape)
        coords = [(int(pk_r), int(pk_d))]
    for rc, dc in coords:
        for dr in range(-guard_r, guard_r + 1):
            rr = rc + dr
            if 0 <= rr < n_r:
                for dd in range(-guard_d, guard_d + 1):
                    mask[rr, (dc + dd) % m_d] = False

    if not np.any(mask):
        return 120.0
    max_spur = float(np.max(p[mask]))
    if max_spur <= 0.0:
        return 120.0
    return 10.0 * math.log10(peak_val / max_spur)


# =============================================================================
# Parabolic Sub-Bin Peak Interpolation
# =============================================================================
def parabolic_subbin_peak(
    rdm_power: np.ndarray,
    r_bin: int,
    d_bin: int,
    use_log: bool = True,
) -> tuple[float, float]:
    """Refine integer ``(r_bin, d_bin)`` via 3-point parabolic interpolation.

    Uses log-power (quadratic fit to Gaussian-like Hann mainlobe) by default,
    with periodic wraparound along Doppler and boundary clamping along Range.
    """
    p = np.asarray(rdm_power, dtype=np.float64)
    n_r, m_d = p.shape
    eps = 1e-12

    def val(r: int, d: int) -> float:
        v = max(float(p[r, d % m_d]), eps)
        return math.log(v) if use_log else math.sqrt(v)

    # Range offset
    if 0 < r_bin < n_r - 1:
        ym = val(r_bin - 1, d_bin)
        y0 = val(r_bin, d_bin)
        yp = val(r_bin + 1, d_bin)
        denom = ym - 2.0 * y0 + yp
        dr = 0.5 * (ym - yp) / denom if abs(denom) > 1e-12 else 0.0
        dr = max(-0.5, min(0.5, dr))
    else:
        dr = 0.0

    # Doppler offset (periodic modulo M_PULSES)
    ym = val(r_bin, d_bin - 1)
    y0 = val(r_bin, d_bin)
    yp = val(r_bin, d_bin + 1)
    denom = ym - 2.0 * y0 + yp
    dd = 0.5 * (ym - yp) / denom if abs(denom) > 1e-12 else 0.0
    dd = max(-0.5, min(0.5, dd))

    return float(r_bin) + dr, (float(d_bin) + dd) % float(m_d)


def extract_subbin_detections(
    rdm_power: np.ndarray,
    detections: list[dict[str, int]],
    physics: RadarPhysics | None = None,
    use_log: bool = True,
) -> list[dict[str, float]]:
    """Convert raw integer CA-CFAR detections into sub-bin physical measurements."""
    phys = physics or RadarPhysics()
    n_r, m_d = rdm_power.shape
    out: list[dict[str, float]] = []
    for det in detections:
        rb = int(det["range_bin"])
        db = int(det["doppler_bin"])
        r_hat, d_hat = parabolic_subbin_peak(rdm_power, rb, db, use_log=use_log)
        snr_db = 10.0 * math.log10(max(det["cut_power"], 1) / max(det["noise_est"], 1))
        out.append(
            {
                "range_bin": float(rb),
                "doppler_bin": float(db),
                "range_bin_sub": r_hat,
                "doppler_bin_sub": d_hat,
                "range_m": phys.bin_to_range_m(r_hat, n_r),
                "doppler_hz": phys.doppler_bin_to_hz(d_hat, m_d),
                "vel_mps": phys.doppler_bin_to_vel_mps(d_hat, m_d),
                "snr_db": snr_db,
            }
        )
    return out


# =============================================================================
# Kalman / Alpha-Beta Tracker + GNN Association + M-of-N Track Manager
# =============================================================================
class KalmanRangeDopplerFilter:
    """2-state Constant-Velocity Range-Doppler filter on ``x = [range_m, vel_mps]^T``.

    Supports both full optimal Kalman covariance updates (``mode="kalman"``)
    and fixed-gain ``alpha-beta`` updates (``mode="alpha_beta"``) while
    exposing innovation covariance ``S`` for Mahalanobis GNN gating.
    """

    def __init__(
        self,
        init_range_m: float,
        init_vel_mps: float,
        sigma_r_m: float = 8.0,
        sigma_v_mps: float = 2.0,
        sigma_a_mps2: float = 4.0,
        mode: str = "kalman",
        alpha: float = 0.55,
        beta: float = 0.35,
    ) -> None:
        self.x = np.array([float(init_range_m), float(init_vel_mps)], dtype=np.float64)
        self.P = np.diag([sigma_r_m ** 2 * 2.0, sigma_v_mps ** 2 * 2.0]).astype(np.float64)
        self.R = np.diag([sigma_r_m ** 2, sigma_v_mps ** 2]).astype(np.float64)
        self.sigma_a = float(sigma_a_mps2)
        self.mode = mode
        self.alpha = float(alpha)
        self.beta = float(beta)

    def predict(self, dt_s: float) -> np.ndarray:
        F = np.array([[1.0, dt_s], [0.0, 1.0]], dtype=np.float64)
        q = self.sigma_a ** 2
        Q = q * np.array(
            [[0.25 * dt_s ** 4, 0.5 * dt_s ** 3], [0.5 * dt_s ** 3, dt_s ** 2]],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x.copy()

    def innovation_cov(self) -> np.ndarray:
        return self.P + self.R

    def mahalanobis_sq(self, z: np.ndarray) -> float:
        y = np.asarray(z, dtype=np.float64) - self.x
        S = self.innovation_cov()
        return float(y.T @ np.linalg.solve(S, y))

    def update(self, z: np.ndarray) -> np.ndarray:
        z_arr = np.asarray(z, dtype=np.float64)
        y = z_arr - self.x
        S = self.innovation_cov()
        if self.mode == "alpha_beta":
            K = np.diag([self.alpha, self.beta])
            self.x = self.x + K @ y
            I_KH = np.eye(2) - K
            self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        else:
            K = np.linalg.solve(S.T, self.P.T).T
            self.x = self.x + K @ y
            I_KH = np.eye(2) - K
            # Joseph stabilized covariance update
            self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x.copy()


@dataclass
class Track:
    """Single radar target track managed by M-of-N lifecycle logic."""

    track_id: int
    kf: KalmanRangeDopplerFilter
    status: str = "TENTATIVE"  # TENTATIVE | CONFIRMED | COASTING | DELETED
    age: int = 1
    hits: int = 1
    consecutive_misses: int = 0
    recent_hits: list[int] = field(default_factory=lambda: [1])
    history: list[tuple[int, float, float]] = field(default_factory=list)


def gnn_associate(
    tracks: list[Track],
    measurements: list[np.ndarray],
    gate_chi2: float = 16.0,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Global Nearest Neighbor (GNN) association via Hungarian algorithm on Mahalanobis^2."""
    n_t = len(tracks)
    n_m = len(measurements)
    if n_t == 0 or n_m == 0:
        return [], list(range(n_t)), list(range(n_m))

    huge = 1e6
    cost = np.full((n_t, n_m), huge, dtype=np.float64)
    for ti, trk in enumerate(tracks):
        for mi, z in enumerate(measurements):
            d2 = trk.kf.mahalanobis_sq(z)
            if d2 <= gate_chi2:
                cost[ti, mi] = d2

    row_ind, col_ind = linear_sum_assignment(cost)
    matched: list[tuple[int, int]] = []
    matched_t: set[int] = set()
    matched_m: set[int] = set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if cost[r, c] <= gate_chi2:
            matched.append((r, c))
            matched_t.add(r)
            matched_m.add(c)

    unmatched_t = [i for i in range(n_t) if i not in matched_t]
    unmatched_m = [j for j in range(n_m) if j not in matched_m]
    return matched, unmatched_t, unmatched_m


class TrackManager:
    """Multi-target radar track manager (GNN + M-of-N confirm + coast/delete)."""

    def __init__(
        self,
        m_confirm: int = 3,
        n_confirm: int = 4,
        max_coast: int = 4,
        gate_chi2: float = 16.0,
        sigma_r_m: float = 8.0,
        sigma_v_mps: float = 2.0,
        sigma_a_mps2: float = 4.0,
        filter_mode: str = "kalman",
    ) -> None:
        self.m_confirm = m_confirm
        self.n_confirm = n_confirm
        self.max_coast = max_coast
        self.gate_chi2 = gate_chi2
        self.sigma_r_m = sigma_r_m
        self.sigma_v_mps = sigma_v_mps
        self.sigma_a_mps2 = sigma_a_mps2
        self.filter_mode = filter_mode
        self.tracks: list[Track] = []
        self.deleted_tracks: list[Track] = []
        self._next_id = 1
        self.frame_idx = 0

    def step(
        self,
        detections_phys: list[dict[str, float]],
        dt_s: float,
    ) -> list[Track]:
        """Predict active tracks, GNN-associate measurements, and apply M-of-N lifecycle."""
        for trk in self.tracks:
            trk.kf.predict(dt_s)
            trk.age += 1

        meas = [np.array([d["range_m"], d["vel_mps"]], dtype=np.float64) for d in detections_phys]
        matched, unmatched_t, unmatched_m = gnn_associate(
            self.tracks, meas, gate_chi2=self.gate_chi2
        )

        for ti, mi in matched:
            trk = self.tracks[ti]
            trk.kf.update(meas[mi])
            trk.hits += 1
            trk.consecutive_misses = 0
            trk.recent_hits.append(1)
            if len(trk.recent_hits) > self.n_confirm:
                trk.recent_hits.pop(0)
            if trk.status in ("TENTATIVE", "COASTING"):
                if trk.status == "COASTING" or sum(trk.recent_hits) >= self.m_confirm:
                    trk.status = "CONFIRMED"
            trk.history.append((self.frame_idx, float(trk.kf.x[0]), float(trk.kf.x[1])))

        survivors: list[Track] = []
        for ti, trk in enumerate(self.tracks):
            if ti in unmatched_t:
                trk.consecutive_misses += 1
                trk.recent_hits.append(0)
                if len(trk.recent_hits) > self.n_confirm:
                    trk.recent_hits.pop(0)
                if trk.status == "CONFIRMED":
                    trk.status = "COASTING"
                if (
                    (trk.status == "TENTATIVE" and trk.consecutive_misses >= 2)
                    or (trk.consecutive_misses > self.max_coast)
                ):
                    trk.status = "DELETED"
                    self.deleted_tracks.append(trk)
                    continue
                trk.history.append((self.frame_idx, float(trk.kf.x[0]), float(trk.kf.x[1])))
            survivors.append(trk)
        self.tracks = survivors

        # Spawn tentative tracks for unmatched measurements
        for mi in unmatched_m:
            z = meas[mi]
            kf = KalmanRangeDopplerFilter(
                init_range_m=float(z[0]),
                init_vel_mps=float(z[1]),
                sigma_r_m=self.sigma_r_m,
                sigma_v_mps=self.sigma_v_mps,
                sigma_a_mps2=self.sigma_a_mps2,
                mode=self.filter_mode,
            )
            trk = Track(
                track_id=self._next_id,
                kf=kf,
                status="CONFIRMED" if self.m_confirm <= 1 else "TENTATIVE",
                history=[(self.frame_idx, float(z[0]), float(z[1]))],
            )
            self._next_id += 1
            self.tracks.append(trk)

        self.frame_idx += 1
        return [t for t in self.tracks if t.status in ("CONFIRMED", "COASTING")]


def evaluate_track_custody(
    truth_trajectories: list[list[tuple[float, float]]],
    confirmed_frames: list[list[tuple[int, float, float]]],
    range_tol_m: float = 40.0,
    vel_tol_mps: float = 8.0,
    warmup_frames: int = 3,
) -> dict[str, float]:
    """Evaluate multi-target track custody (continuity, ID swaps, RMSE) after warmup.

    Args:
        truth_trajectories: Per-target list over frames of ``(true_range_m, true_vel_mps)``.
        confirmed_frames: Per-frame list of ``(track_id, est_range_m, est_vel_mps)``.
    """
    n_targets = len(truth_trajectories)
    n_frames = len(confirmed_frames)
    total_eval = 0
    covered_eval = 0
    id_swaps = 0
    dominant_ids: list[int | None] = [None] * n_targets
    r_errs: list[float] = []
    v_errs: list[float] = []

    for f in range(warmup_frames, n_frames):
        ests = confirmed_frames[f]
        for ti in range(n_targets):
            total_eval += 1
            tr_r, tr_v = truth_trajectories[ti][f]
            best = None
            best_score = float("inf")
            for tid, er, ev in ests:
                dr = abs(er - tr_r)
                dv = abs(ev - tr_v)
                if dr <= range_tol_m and dv <= vel_tol_mps:
                    score = (dr / range_tol_m) ** 2 + (dv / vel_tol_mps) ** 2
                    if score < best_score:
                        best_score = score
                        best = (tid, er, ev)
            if best is not None:
                tid, er, ev = best
                covered_eval += 1
                r_errs.append(er - tr_r)
                v_errs.append(ev - tr_v)
                if dominant_ids[ti] is None:
                    dominant_ids[ti] = tid
                elif dominant_ids[ti] != tid:
                    id_swaps += 1
                    dominant_ids[ti] = tid

    custody = covered_eval / float(max(total_eval, 1))
    r_rmse = float(np.sqrt(np.mean(np.square(r_errs)))) if r_errs else float("inf")
    v_rmse = float(np.sqrt(np.mean(np.square(v_errs)))) if v_errs else float("inf")
    return {
        "custody_ratio": custody,
        "id_swaps": float(id_swaps),
        "range_rmse_m": r_rmse,
        "vel_rmse_mps": v_rmse,
    }
