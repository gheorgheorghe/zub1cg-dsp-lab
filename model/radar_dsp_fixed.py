"""Stage 2 Bit-Exact Fixed-Point Radar DSP Golden Model (Echo Gen, R2SDF FFT, MTI, 2D CA-CFAR).

Matches ``rtl/radar_rf/`` bit-for-bit (0-LSB):
  - ``sv_radar_echo_gen.sv``   <-> ``generate_echo_cpi_int16``
  - ``sv_fft_radix2.sv``       <-> ``r2sdf_fft_fixed_1d``
  - ``sv_ca_cfar_2d.sv``       <-> ``ca_cfar_2d_int``
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from model.radar_physics import (
    ECHO_COS_QW_Q15,
    FFT_COS_Q15,
    PRNG_DEFAULT_SEED,
    EchoGenState,
    RadarEchoConfig,
    RadarPhysics,
    TargetSpec,
    _SALT_0,
    _SALT_1,
    _SALT_2,
    _SALT_3,
    _SALT_CLUT,
)

_FAST_C_LIB: ctypes.CDLL | None = None
_FAST_C_PROBED: bool = False
_ECHO_COS_QW_I32 = np.ascontiguousarray(ECHO_COS_QW_Q15, dtype=np.int32)


def _load_fast_c_lib() -> ctypes.CDLL | None:
    """Lazy-compile and load ``model/_radar_dsp_fast.so`` for 50x-250x echo/PRNG speedup."""
    global _FAST_C_LIB, _FAST_C_PROBED
    if _FAST_C_PROBED:
        return _FAST_C_LIB
    _FAST_C_PROBED = True

    here = Path(__file__).resolve().parent
    src = here / "_radar_dsp_fast.c"
    so = here / "_radar_dsp_fast.so"
    if not src.is_file():
        return None

    need_build = (not so.is_file()) or (src.stat().st_mtime > so.stat().st_mtime)
    if need_build:
        tmp_so = here / f"_radar_dsp_fast.{Path().resolve().name}.tmp.so"
        built = False
        for flags in (["-O3", "-march=native"], ["-O3"]):
            cmd = [
                "gcc",
                "-std=c99",
                *flags,
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                str(src),
                "-o",
                str(tmp_so),
            ]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                tmp_so.replace(so)
                built = True
                break
            except Exception:
                tmp_so.unlink(missing_ok=True)
        if not built:
            return None

    try:
        lib = ctypes.CDLL(str(so))
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        i16_p = ctypes.POINTER(ctypes.c_int16)

        lib.xorshift32_clt_noise_c.argtypes = [
            u32_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            i64_p,
            i64_p,
        ]
        lib.xorshift32_clt_noise_c.restype = None

        lib.generate_echo_cpi_c.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            u32_p,
            u32_p,
            u32_p,
            i32_p,
            i32_p,
            u32_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_int32,
            i16_p,
            i16_p,
        ]
        lib.generate_echo_cpi_c.restype = ctypes.c_int
        _FAST_C_LIB = lib
    except Exception:
        _FAST_C_LIB = None
    return _FAST_C_LIB


def has_fast_c_backend() -> bool:
    """Return True if the compiled C99 bit-exact xorshift32/echo kernel is loaded."""
    return _load_fast_c_lib() is not None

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
    *,
    use_c: bool = True,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, EchoGenState]:
    """Generate one CPI of Q1.15 baseband I/Q samples bit-exact to sv_radar_echo_gen.sv.

    Uses the compiled C99 kernel ``_radar_dsp_fast.so`` by default (0-LSB identical to
    the pure-Python reference, ~100x-300x faster), with automatic pure-Python fallback.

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

    lib = _load_fast_c_lib() if use_c else None
    if lib is not None and len(targets) <= 16:
        base_p_list: list[int] = []
        phase_r_list: list[int] = []
        phase_d_list: list[int] = []
        amp_list: list[int] = []

        for t_idx in range(n_tgt):
            if t_idx >= len(targets):
                continue
            tgt = targets[t_idx]
            phase_r = RadarPhysics.bin_to_phase_inc_u32(tgt.range_bin, n)
            phase_d = RadarPhysics.bin_to_phase_inc_u32(tgt.doppler_bin, m)
            base_p = int(st.pulse_phase[t_idx]) & 0xFFFFFFFF
            if tgt.enable and tgt.amp_q15 > 0:
                base_p_list.append(base_p)
                phase_r_list.append(phase_r & 0xFFFFFFFF)
                phase_d_list.append(phase_d & 0xFFFFFFFF)
                amp_list.append(int(tgt.amp_q15) & 0xFFFF)
            st.pulse_phase[t_idx] = (base_p + m * phase_d) & 0xFFFFFFFF

        n_active = len(base_p_list)
        base_p_arr = np.asarray(base_p_list if n_active else [0], dtype=np.uint32)
        phase_r_arr = np.asarray(phase_r_list if n_active else [0], dtype=np.uint32)
        phase_d_arr = np.asarray(phase_d_list if n_active else [0], dtype=np.uint32)
        amp_arr = np.asarray(amp_list if n_active else [0], dtype=np.int32)
        rng_arr = np.asarray([int(x) & 0xFFFFFFFF for x in st.rng], dtype=np.uint32)

        iq_i = np.empty((m, n), dtype=np.int16)
        iq_q = np.empty((m, n), dtype=np.int16)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        i16_p = ctypes.POINTER(ctypes.c_int16)

        clut_seed = _safe_seed(eff_seed, _SALT_CLUT)
        rc = lib.generate_echo_cpi_c(
            ctypes.c_int32(m),
            ctypes.c_int32(n),
            ctypes.c_int32(n_active),
            base_p_arr.ctypes.data_as(u32_p),
            phase_r_arr.ctypes.data_as(u32_p),
            phase_d_arr.ctypes.data_as(u32_p),
            amp_arr.ctypes.data_as(i32_p),
            _ECHO_COS_QW_I32.ctypes.data_as(i32_p),
            rng_arr.ctypes.data_as(u32_p),
            ctypes.c_int32(int(cfg.noise_amp) & 0xFFFF),
            ctypes.c_int32(int(cfg.noise_shift) & 0xF),
            ctypes.c_uint32(clut_seed),
            ctypes.c_int32(int(cfg.clutter_amp) & 0xFFFF),
            iq_i.ctypes.data_as(i16_p),
            iq_q.ctypes.data_as(i16_p),
        )
        if rc == 0:
            st.rng = [int(x) for x in rng_arr]
            if return_state:
                return iq_i, iq_q, st
            return iq_i, iq_q

    # Pure-Python/NumPy fallback (exact bit-for-bit reference)
    return _generate_echo_cpi_int16_py(cfg, targets, state=state, return_state=return_state)


def _generate_echo_cpi_int16_py(
    cfg: RadarEchoConfig,
    targets: list[TargetSpec],
    state: EchoGenState | None = None,
    return_state: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, EchoGenState]:
    """Pure-Python/NumPy reference implementation of ``generate_echo_cpi_int16``."""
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

