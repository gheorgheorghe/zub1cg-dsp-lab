#!/usr/bin/env python3
"""Generate 128-bit cint32 PLIO stimuli & verify x86simulator / aiesimulator outputs.

Supports all three XCVE2302 2D Radar FFT profiles:
  - Profile 0: 256 x 64   (2 lanes, real Torrance 8 deg urban rooftop clutter + moving targets)
  - Profile 1: 1024 x 512 (4 lanes, 80 dB DC clutter + -60 dBc moving target + -85 dBc thermal floor)
  - Profile 2: 2048 x 1024 (4 lanes, 80 dB DC clutter + -60 dBc moving target + -85 dBc thermal floor)

PLIO 128-bit text format (Vitis 2024.2 x86simulator / aiesimulator):
  Each line carries 2 cint32 samples = 4 signed int32 integers: "re0 im0 re1 im1".
  aiesimulator output files interleave "T <time> <unit>" timestamp lines before data lines.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

AIE_DIR = Path(__file__).resolve().parent
REPO_ROOT = AIE_DIR.parent
if str(AIE_DIR) not in sys.path:
    sys.path.insert(0, str(AIE_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.radar_clutter_mitigation import (  # noqa: E402
    PmSpurNotchConfig,
    apply_conjugate_phase_pm_notch,
    get_doppler_window,
)
from run_ve2302_benchmark import (  # noqa: E402
    C_MPS,
    FC_HZ,
    PRF_HZ,
    _make_torrance_rc_cube,
    load_emulator,
    run_cpp_2d_fft,
)

PROFILE_SPECS: dict[int, dict[str, Any]] = {
    0: {
        "name": "PROFILE_ZUBOARD_PARITY",
        "n_range": 256,
        "m_pulses": 64,
        "lanes": 2,
        "range_shift": 5,
        "doppler_shift": 0,
        "scene": "torrance_8deg",
    },
    1: {
        "name": "PROFILE_MEMTILE_SWEETSPOT",
        "n_range": 1024,
        "m_pulses": 512,
        "lanes": 4,
        "range_shift": 8,
        "doppler_shift": 0,
        "scene": "synthetic_80db_dr",
    },
    2: {
        "name": "PROFILE_CANONICAL_2048x1024",
        "n_range": 2048,
        "m_pulses": 1024,
        "lanes": 4,
        "range_shift": 9,
        "doppler_shift": 0,
        "scene": "synthetic_80db_dr",
    },
}


def build_scene_fast_time_iq(profile: int, *, peak_fs_frac: float = 0.42) -> dict[str, Any]:
    """Construct pulse-major [M x N] fast-time IQ and quantized int32 input arrays."""
    spec = PROFILE_SPECS[profile]
    n_r = int(spec["n_range"])
    m_p = int(spec["m_pulses"])

    if profile == 0:
        # Real Torrance 8 deg rooftop clutter + Branch A PM-spur notch + injected moving target
        x_rc_raw, _ = _make_torrance_rc_cube(m_p, seed=20261203)
        pm_res = apply_conjugate_phase_pm_notch(x_rc_raw, cfg=PmSpurNotchConfig(prf_hz=PRF_HZ))
        x_rc = pm_res.x_rc_clean.copy()
        w = get_doppler_window(m_p, "blackman_harris_92").weights
        noise_ref = float(np.sum(w * w))
        w_sum = float(np.sum(w))
        c_pow = np.abs(np.fft.fft(x_rc * w[None, :], axis=1)[:, 0]) ** 2
        peak_r = int(np.argmax(c_pow))
        # Inject a 22 dB SNR moving target at +18 m/s inside the peak clutter range gate
        lam_m = C_MPS / FC_HZ
        t_m = np.arange(m_p, dtype=np.float64) / PRF_HZ
        fd = -2.0 * 18.0 / lam_m
        amp = math.sqrt((10.0 ** (22.0 / 10.0)) * noise_ref) / w_sum
        x_rc[peak_r, :] += amp * np.exp(1j * 2.0 * np.pi * fd * t_m)
        # Convert range-compressed [N x M] back to fast-time pulse-major [M x N]
        iq_pm = (np.fft.ifft(x_rc, axis=0) * math.sqrt(n_r)).T
        target_info = {"r_bin": peak_r, "v_mps": 18.0, "scene": "torrance_8deg_pm_notched"}
    else:
        rng = np.random.default_rng(20261211 + profile)
        r_bin = n_r // 4
        d_bin = m_p // 5
        t_m = np.arange(m_p, dtype=np.float64)
        x_rc = (3e-5 / math.sqrt(2.0)) * (
            rng.standard_normal((n_r, m_p)) + 1j * rng.standard_normal((n_r, m_p))
        )
        x_rc[r_bin, :] += 1.0 + 1e-3 * np.exp(1j * 2.0 * np.pi * d_bin * t_m / m_p)
        iq_pm = (np.fft.ifft(x_rc, axis=0) * n_r).T
        target_info = {"r_bin": r_bin, "d_bin": d_bin, "target_dbc_nom": -60.0, "scene": "synthetic_80db_clutter"}

    # DSPLib fft_ifft_dit_1ch_graph keeps intermediate Stockham radix-4 stages unscaled
    # and applies TP_SHIFT only on the final rank. Reserve log2(N)+1 bits of headroom at
    # the fast-time input so the Range FFT never saturates an intermediate int32 buffer.
    peak = float(max(np.max(np.abs(iq_pm.real)), np.max(np.abs(iq_pm.imag)), 1e-12))
    scale = (peak_fs_frac / float(n_r)) * float((1 << 31) - 1) / peak
    in_re = np.ascontiguousarray(np.round(iq_pm.real * scale), dtype=np.int32)
    in_im = np.ascontiguousarray(np.round(iq_pm.imag * scale), dtype=np.int32)

    return {
        "profile": profile,
        "spec": spec,
        "iq_pm": iq_pm,
        "in_re": in_re,
        "in_im": in_im,
        "scale": scale,
        "target_info": target_info,
    }


def write_plio_128bit_cint32(path: Path, re_arr: np.ndarray, im_arr: np.ndarray, niter: int) -> int:
    """Write 128-bit PLIO cint32 file (4 int32s per line: re0 im0 re1 im1) repeated niter times."""
    flat_re = np.ascontiguousarray(re_arr, dtype=np.int32).ravel()
    flat_im = np.ascontiguousarray(im_arr, dtype=np.int32).ravel()
    if flat_re.size % 2 != 0:
        raise ValueError(f"cint32 count must be even for 128-bit PLIO, got {flat_re.size}")
    interleaved = np.empty(flat_re.size * 2, dtype=np.int32)
    interleaved[0::2] = flat_re
    interleaved[1::2] = flat_im
    rows = interleaved.reshape(-1, 4)
    lines = [f"{r[0]} {r[1]} {r[2]} {r[3]}\n" for r in rows]
    block = "".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for _ in range(niter):
            fh.write(block)
    return rows.shape[0] * niter


def generate_stimulus(profile: int, niter: int, data_dir: Path, ref_path: Path) -> dict[str, Any]:
    """Generate PLIO stimulus files for all lanes and save reference arrays."""
    scene = build_scene_fast_time_iq(profile)
    spec = scene["spec"]
    n_r = int(spec["n_range"])
    m_p = int(spec["m_pulses"])
    lanes = int(spec["lanes"])
    rows_per_lane = m_p // lanes

    in_re = scene["in_re"]
    in_im = scene["in_im"]
    data_dir.mkdir(parents=True, exist_ok=True)

    for lane in range(lanes):
        r0 = lane * rows_per_lane
        r1 = r0 + rows_per_lane
        p_in = data_dir / f"in_fast_iq_lane{lane}.txt"
        write_plio_128bit_cint32(p_in, in_re[r0:r1, :], in_im[r0:r1, :], niter=niter)

    # Compute FP64, FP32, and C++17 bit-exact reference outputs for 1 CPI
    w = get_doppler_window(m_p, "blackman_harris_92").weights
    iq_pm = scene["iq_pm"]
    spec_fp64 = np.fft.fft((np.fft.fft(iq_pm, axis=1).T) * w[None, :], axis=1)
    spec_fp32 = np.fft.fft(
        (np.fft.fft(iq_pm.astype(np.complex64), axis=1).T) * w.astype(np.float32)[None, :],
        axis=1,
    ).astype(np.complex64)

    lib = load_emulator()
    spec_cpp, meta_cpp = run_cpp_2d_fft(lib, iq_pm, twiddle_bits=15, apply_bh92=True)

    ref_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ref_path,
        profile=np.int32(profile),
        n_range=np.int32(n_r),
        m_pulses=np.int32(m_p),
        lanes=np.int32(lanes),
        niter=np.int32(niter),
        scale=np.float64(scene["scale"]),
        spec_fp64_re=spec_fp64.real,
        spec_fp64_im=spec_fp64.imag,
        spec_fp32_re=spec_fp32.real,
        spec_fp32_im=spec_fp32.imag,
        spec_cpp_re=spec_cpp.real,
        spec_cpp_im=spec_cpp.imag,
        target_info_json=json.dumps(scene["target_info"]),
        meta_cpp_json=json.dumps(meta_cpp),
    )
    return {
        "profile": profile,
        "grid": f"{n_r}x{m_p}",
        "lanes": lanes,
        "niter": niter,
        "data_dir": str(data_dir),
        "ref_path": str(ref_path),
    }


def _parse_time_ns(tokens: list[str]) -> float:
    """Convert Vitis aiesimulator 'T <val> <unit>' timestamp to nanoseconds."""
    val = float(tokens[1])
    unit = tokens[2].lower() if len(tokens) > 2 else "ns"
    if unit == "ps":
        return val * 1e-3
    if unit == "ns":
        return val
    if unit == "us":
        return val * 1e3
    if unit == "ms":
        return val * 1e6
    if unit == "s":
        return val * 1e9
    return val


def read_plio_128bit_cint32(path: Path) -> tuple[np.ndarray, list[tuple[int, float]]]:
    """Read 128-bit PLIO cint32 output file, returning complex64/128 integer array and (sample_idx, time_ns)."""
    vals: list[int] = []
    timestamps: list[tuple[int, float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("T ") or line.startswith("T\t"):
                toks = line.split()
                if len(toks) >= 2:
                    timestamps.append((len(vals) // 2, _parse_time_ns(toks)))
                continue
            if line.startswith("TLAST"):
                continue
            parts = line.split()
            for p in parts:
                vals.append(int(p))
    arr = np.asarray(vals, dtype=np.int32)
    if arr.size % 2 != 0:
        raise ValueError(f"Odd int32 count ({arr.size}) in {path}")
    c_arr = arr[0::2].astype(np.float64) + 1j * arr[1::2].astype(np.float64)
    return c_arr, timestamps


def verify_sim_output(profile: int, out_dir: Path, ref_path: Path, niter: int | None = None) -> dict[str, Any]:
    """Compare x86simulator or aiesimulator PLIO outputs against FP64, FP32, and C++17 emulator."""
    ref = np.load(ref_path, allow_pickle=False)
    n_r = int(ref["n_range"])
    m_p = int(ref["m_pulses"])
    lanes = int(ref["lanes"])
    niter_ref = int(ref["niter"]) if niter is None else int(niter)
    scale = float(ref["scale"])
    spec_fp64 = ref["spec_fp64_re"] + 1j * ref["spec_fp64_im"]
    spec_fp32 = ref["spec_fp32_re"] + 1j * ref["spec_fp32_im"]
    spec_cpp = ref["spec_cpp_re"] + 1j * ref["spec_cpp_im"]
    target_info = json.loads(str(ref["target_info_json"]))

    cols_per_lane = n_r // lanes
    samples_per_cpi_per_lane = cols_per_lane * m_p
    spec = PROFILE_SPECS[profile]
    total_shift = int(spec["range_shift"]) + int(spec["doppler_shift"])
    undo_scale = float(1 << total_shift) / scale

    lane_arrays: list[np.ndarray] = []
    lane_ts: list[list[tuple[int, float]]] = []
    for lane in range(lanes):
        p_out = out_dir / f"out_rdm_lane{lane}.txt"
        if not p_out.exists():
            raise FileNotFoundError(f"Missing simulator output: {p_out}")
        c_arr, ts = read_plio_128bit_cint32(p_out)
        lane_arrays.append(c_arr)
        lane_ts.append(ts)

    actual_cpis = min(arr.size // samples_per_cpi_per_lane for arr in lane_arrays)
    if actual_cpis < 1:
        raise RuntimeError(
            f"Incomplete CPI in {out_dir}: got {[a.size for a in lane_arrays]} samples, "
            f"need {samples_per_cpi_per_lane} per lane"
        )

    # Reassemble CPI 0 (and check CPIs 1..actual_cpis-1 match CPI 0 bit-exactly when stimulus repeated)
    cpis_spec: list[np.ndarray] = []
    for cpi_idx in range(actual_cpis):
        cube = np.zeros((n_r, m_p), dtype=np.complex128)
        for lane in range(lanes):
            s0 = cpi_idx * samples_per_cpi_per_lane
            s1 = s0 + samples_per_cpi_per_lane
            c0 = lane * cols_per_lane
            c1 = c0 + cols_per_lane
            cube[c0:c1, :] = lane_arrays[lane][s0:s1].reshape(cols_per_lane, m_p)
        cpis_spec.append(cube * undo_scale)

    spec_sim = cpis_spec[0]
    cpi_bit_exact_repeat = True
    for cpi_idx in range(1, actual_cpis):
        if not np.array_equal(cpis_spec[cpi_idx], spec_sim):
            cpi_bit_exact_repeat = False

    p_fp64 = np.abs(spec_fp64) ** 2
    p_fp32 = np.abs(spec_fp32.astype(np.complex128)) ** 2
    p_cpp = np.abs(spec_cpp) ** 2
    p_sim = np.abs(spec_sim) ** 2

    def _sqnr(sig: np.ndarray, err: np.ndarray) -> float:
        return float(10.0 * np.log10(np.sum(np.abs(sig) ** 2) / max(np.sum(np.abs(err) ** 2), 1e-30)))

    sqnr_vs_fp64_complex = _sqnr(spec_fp64, spec_sim - spec_fp64)
    sqnr_vs_fp64_power = _sqnr(p_fp64, p_sim - p_fp64)
    sqnr_vs_fp32_complex = _sqnr(spec_fp32, spec_sim - spec_fp32)
    sqnr_vs_fp32_power = _sqnr(p_fp32, p_sim - p_fp32)
    sqnr_vs_cpp_complex = _sqnr(spec_cpp, spec_sim - spec_cpp)
    sqnr_vs_cpp_power = _sqnr(p_cpp, p_sim - p_cpp)

    # Check exact raw int32 difference against C++17 emulator
    raw_sim_re = np.round(spec_sim.real / undo_scale).astype(np.int64)
    raw_sim_im = np.round(spec_sim.imag / undo_scale).astype(np.int64)
    raw_cpp_re = np.round(spec_cpp.real / undo_scale).astype(np.int64)
    raw_cpp_im = np.round(spec_cpp.imag / undo_scale).astype(np.int64)
    max_lsb_diff_vs_cpp = int(
        max(np.max(np.abs(raw_sim_re - raw_cpp_re)), np.max(np.abs(raw_sim_im - raw_cpp_im)))
    )

    # Extract PLIO timestamp metrics (present for aiesimulator)
    cpi_timing: dict[str, Any] = {}
    if all(len(ts) > 0 for ts in lane_ts):
        cpi_first_ns: list[float] = []
        cpi_last_ns: list[float] = []
        for cpi_idx in range(actual_cpis):
            s0 = cpi_idx * samples_per_cpi_per_lane
            s1 = s0 + samples_per_cpi_per_lane
            starts = []
            ends = []
            for ts in lane_ts:
                in_cpi = [t for (idx, t) in ts if s0 <= idx < s1]
                if in_cpi:
                    starts.append(in_cpi[0])
                    ends.append(in_cpi[-1])
            if starts and ends:
                cpi_first_ns.append(min(starts))
                cpi_last_ns.append(max(ends))
        cpi_timing["cpi_first_out_ns"] = [round(x, 2) for x in cpi_first_ns]
        cpi_timing["cpi_last_out_ns"] = [round(x, 2) for x in cpi_last_ns]
        if len(cpi_last_ns) >= 1:
            cpi_timing["cpi0_e2e_latency_us"] = round(cpi_last_ns[0] / 1e3, 3)
        if len(cpi_last_ns) >= 2:
            # Steady-state CPI Initiation Interval from last CPI gap (avoids cold start)
            gaps_ns = [cpi_last_ns[i] - cpi_last_ns[i - 1] for i in range(1, len(cpi_last_ns))]
            start_gaps_ns = [cpi_first_ns[i] - cpi_first_ns[i - 1] for i in range(1, len(cpi_first_ns))]
            cpi_timing["cpi_end_gaps_us"] = [round(g / 1e3, 3) for g in gaps_ns]
            cpi_timing["cpi_start_gaps_us"] = [round(g / 1e3, 3) for g in start_gaps_ns]
            cpi_timing["steady_state_ii_us"] = round(gaps_ns[-1] / 1e3, 3)
            cpi_timing["steady_state_cpi_per_s"] = round(1e9 / max(gaps_ns[-1], 1.0), 1)

    # Measure target amplitude parity vs. FP32 in the target bin
    target_metrics: dict[str, Any] = {}
    if "r_bin" in target_info:
        rb = int(target_info["r_bin"])
        if "d_bin" in target_info:
            db = int(target_info["d_bin"])
        else:
            # Find bin nearest to injected velocity v_mps
            lam_m = C_MPS / FC_HZ
            fd = -2.0 * float(target_info["v_mps"]) / lam_m
            freqs = np.fft.fftfreq(m_p, d=1.0 / PRF_HZ)
            db = int(np.argmin(np.abs(freqs - fd)))
        tgt_dbc_sim = float(10.0 * np.log10(max(p_sim[rb, db], 1e-30) / max(p_sim[rb, 0], 1e-30)))
        tgt_dbc_fp32 = float(10.0 * np.log10(max(p_fp32[rb, db], 1e-30) / max(p_fp32[rb, 0], 1e-30)))
        tgt_dbc_fp64 = float(10.0 * np.log10(max(p_fp64[rb, db], 1e-30) / max(p_fp64[rb, 0], 1e-30)))
        target_metrics = {
            "r_bin": rb,
            "d_bin": db,
            "target_dbc_sim": round(tgt_dbc_sim, 4),
            "target_dbc_fp32": round(tgt_dbc_fp32, 4),
            "target_dbc_fp64": round(tgt_dbc_fp64, 4),
            "target_err_vs_fp32_db": round(abs(tgt_dbc_sim - tgt_dbc_fp32), 5),
        }

    return {
        "profile": profile,
        "grid_label": f"{n_r}x{m_p}",
        "lanes": lanes,
        "niter_expected": niter_ref,
        "niter_observed": actual_cpis,
        "cpi_bit_exact_repeat": cpi_bit_exact_repeat,
        "target_info": target_info,
        "target_metrics": target_metrics,
        "sqnr_vs_fp64_complex_db": round(sqnr_vs_fp64_complex, 2),
        "sqnr_vs_fp64_power_db": round(sqnr_vs_fp64_power, 2),
        "sqnr_vs_fp32_complex_db": round(sqnr_vs_fp32_complex, 2),
        "sqnr_vs_fp32_power_db": round(sqnr_vs_fp32_power, 2),
        "sqnr_vs_cpp_emu_complex_db": round(sqnr_vs_cpp_complex, 2),
        "sqnr_vs_cpp_emu_power_db": round(sqnr_vs_cpp_power, 2),
        "max_lsb_diff_vs_cpp_emu": max_lsb_diff_vs_cpp,
        "zero_output_bins": int(np.sum((raw_sim_re == 0) & (raw_sim_im == 0))),
        "total_bins": int(n_r * m_p),
        "plio_timing": cpi_timing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PLIO stimuli and verify AIE simulator outputs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("gen", help="Generate 128-bit cint32 PLIO input files")
    p_gen.add_argument("--profile", type=int, required=True, choices=[0, 1, 2])
    p_gen.add_argument("--niter", type=int, default=3)
    p_gen.add_argument("--data-dir", type=Path, default=AIE_DIR / "data")
    p_gen.add_argument("--ref-path", type=Path, default=None)

    p_ver = sub.add_parser("verify", help="Verify simulator output files against FP64/FP32/C++17")
    p_ver.add_argument("--profile", type=int, required=True, choices=[0, 1, 2])
    p_ver.add_argument("--out-dir", type=Path, required=True)
    p_ver.add_argument("--ref-path", type=Path, default=None)
    p_ver.add_argument("--niter", type=int, default=None)

    args = parser.parse_args()
    ref_path = args.ref_path or (AIE_DIR / "build" / f"stim_ref_p{args.profile}.npz")
    if args.cmd == "gen":
        info = generate_stimulus(args.profile, args.niter, args.data_dir, ref_path)
        print(json.dumps(info, indent=2))
    else:
        res = verify_sim_output(args.profile, args.out_dir, ref_path, niter=args.niter)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
