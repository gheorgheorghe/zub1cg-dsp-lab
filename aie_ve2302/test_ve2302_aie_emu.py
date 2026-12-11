"""Verification suite for XCVE2302 AIE-ML cint32 x cint16 2D FFT emulator & resource model."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

AIE_DIR = Path(__file__).resolve().parent
REPO_ROOT = AIE_DIR.parent
if str(AIE_DIR) not in sys.path:
    sys.path.insert(0, str(AIE_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_ve2302_benchmark import (  # noqa: E402
    DEVICES,
    ensure_emulator_built,
    evaluate_2d_fft_architecture,
    load_emulator,
    run_cpp_2d_fft,
    run_synthetic_dr_stress,
    run_torrance_clutter_verification,
)


@pytest.fixture(scope="module")
def emu_lib():
    return load_emulator()


def test_cpp17_build_and_cli_selftest() -> None:
    so_path = ensure_emulator_built()
    cli_path = AIE_DIR / "build" / "aieml_cint32_emu_cli"
    assert so_path.exists()
    assert cli_path.exists()

    proc = subprocess.run([str(cli_path)], check=True, capture_output=True, text=True)
    payload = json.loads(proc.stdout)
    assert payload["provenance"] == "SOFTWARE_EMULATED_BIT_EXACT"
    assert len(payload["cases"]) == 2
    for case in payload["cases"]:
        assert case["overflows"] == 0
        assert abs(case["target_dbc"] - (-60.0)) < 0.01


@pytest.mark.parametrize("profile_id", [0, 1, 2])
def test_vitis_config_header_syntax_all_profiles(profile_id: int) -> None:
    """Ensure radar_2d_fft_config.h compiles with zero warnings and passes static_assert for all 3 profiles."""
    cmd = [
        "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
        "-fsyntax-only", "-x", "c++",
        f"-I{AIE_DIR / 'src'}",
        f"-DRADAR_PROFILE={profile_id}",
        "-",
    ]
    subprocess.run(cmd, input='#include "radar_2d_fft_config.h"\n', text=True, check=True)


@pytest.mark.parametrize("n_r,m_p", [(64, 64), (128, 64), (256, 128), (512, 256)])
def test_mixed_radix_2_4_dit_accuracy(emu_lib, n_r: int, m_p: int) -> None:
    """Verify both pure radix-4 (even log2) and mixed-radix-2/4 (odd log2) 2D FFTs."""
    rng = np.random.default_rng(1000 + n_r + m_p)
    # 70 dB DC clutter + -50 dBc moving target + -80 dBc thermal floor
    t_m = np.arange(m_p, dtype=np.float64)
    x_rc = (1e-4 / np.sqrt(2.0)) * (rng.standard_normal((n_r, m_p)) + 1j * rng.standard_normal((n_r, m_p)))
    x_rc[n_r // 3, :] += 1.0 + 3.16e-3 * np.exp(1j * 2.0 * np.pi * (m_p // 4) * t_m / m_p)
    iq_pm = (np.fft.ifft(x_rc, axis=0) * n_r).T

    spec_cpp, meta = run_cpp_2d_fft(emu_lib, iq_pm, twiddle_bits=15, apply_bh92=True)
    assert meta["overflow_count"] == 0
    assert meta["zero_bin_pct"] == 0.0

    from model.radar_clutter_mitigation import get_doppler_window

    w = get_doppler_window(m_p, "blackman_harris_92").weights
    spec_ref = np.fft.fft((np.fft.fft(iq_pm, axis=1).T) * w[None, :], axis=1)
    p_ref = np.abs(spec_ref) ** 2
    p_cpp = np.abs(spec_cpp) ** 2
    sqnr_power = 10.0 * np.log10(np.sum(p_ref ** 2) / np.sum((p_cpp - p_ref) ** 2))
    assert sqnr_power > 100.0


def test_synthetic_dr_stress_sqnr_and_zero_overflows(emu_lib) -> None:
    rows = run_synthetic_dr_stress(emu_lib)
    assert len(rows) == 3
    for r in rows:
        assert r["provenance"] == "SOFTWARE_EMULATED_BIT_EXACT"
        assert r["overflow_count"] == 0
        assert r["cint32_cint16_power_sqnr_db"] > 100.0
        assert r["cint32_cint16_complex_sqnr_db"] > 95.0
        assert r["target_err_vs_fp32_db"] <= 0.01


def test_torrance_clutter_parity_and_mdv_preservation(emu_lib) -> None:
    tor = run_torrance_clutter_verification(emu_lib)
    assert tor["provenance"] == "SOFTWARE_EMULATED_BIT_EXACT"
    assert tor["cint32_cint16_power_sqnr_db"] > 100.0
    assert tor["cint32_cint16_complex_sqnr_db"] > 94.0
    assert tor["max_target_err_vs_fp32_db"] <= 0.01
    assert tor["cint32_cint16_overflow_count"] == 0
    assert tor["cint32_cint16_zero_bin_pct"] == 0.0
    assert tor["fixed18_zero_bin_pct"] > 30.0
    assert tor["mdv_exact_match_fp32"] is True
    assert all(t["detected"] for t in tor["targets_cint32_cint16"])
    assert tor["full_2d_256x64"]["power_sqnr_db"] > 100.0
    assert tor["full_2d_256x64"]["overflow_count"] == 0


def test_xcve2302_tile_and_memtile_accounting() -> None:
    dev = DEVICES["xcve2302"]
    assert dev["aie_tiles"] == 34
    assert dev["mem_tiles"] == 17
    assert dev["mem_tile_total_mb"] == 8.5

    # 1. ZUBoard parity (256x64): fits easily on-chip and beats ZUBoard 81.92 us PL latency
    r256 = evaluate_2d_fft_architecture(256, 64, lanes=2, device_key="xcve2302")
    assert r256["compute_tiles_used"] == 6
    assert r256["fits_onchip_pingpong"] is True
    assert r256["corner_turn_mode"] == "ON_CHIP_MEMTILE_PINGPONG"
    assert r256["timing_1lp_1ghz"]["cpi_ii_us"] < DEVICES["xczu1cg"]["measured_256x64_latency_us"]

    # 2. MemTile sweetspot (1024x512): 4 MB single / 8 MB ping-pong fits in 8.5 MB (16/17 MemTiles)
    r1024 = evaluate_2d_fft_architecture(1024, 512, lanes=4, device_key="xcve2302")
    assert r1024["compute_tiles_used"] == 12
    assert r1024["cube_mb_single"] == 4.0
    assert r1024["cube_mb_pingpong"] == 8.0
    assert r1024["mem_tiles_used"] == 16
    assert r1024["fits_onchip_pingpong"] is True
    assert r1024["timing_1lp_1ghz"]["rt_margin_x"] > 20.0

    # 3. Canonical 2048x1024: 16 MB MUST flag MemTile spill on XCVE2302 + casc_len=2 for 2048-pt FFT
    r2048_ve23 = evaluate_2d_fft_architecture(2048, 1024, lanes=4, device_key="xcve2302")
    assert r2048_ve23["cube_mb_single"] == 16.0
    assert r2048_ve23["fits_onchip_single"] is False
    assert r2048_ve23["fits_onchip_pingpong"] is False
    assert r2048_ve23["corner_turn_mode"] == "LPDDR4_NOC_GMIO_SPILL"
    assert r2048_ve23["range_fft_spec"]["casc_len"] == 2
    assert r2048_ve23["compute_tiles_used"] == 16
    assert r2048_ve23["timing_1lp_1ghz"]["meets_realtime"] is True

    # 4. Same 2048x1024 on XCVE2802 (19 MB MemTiles) fits single-buffered on-chip
    r2048_ve28 = evaluate_2d_fft_architecture(2048, 1024, lanes=4, device_key="xcve2802")
    assert r2048_ve28["fits_onchip_single"] is True
    assert r2048_ve28["corner_turn_mode"] == "ON_CHIP_MEMTILE_SINGLE_BUF"


def test_metrics_manifest_provenance_integrity() -> None:
    json_path = REPO_ROOT / "studies" / "ve2302_aieml_cint32_fft_metrics.json"
    html_path = REPO_ROOT / "studies" / "ve2302_aieml_cint32_fft_study.html"
    assert json_path.exists()
    assert html_path.exists()

    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    assert manifest["receipt"]["aiesimulator_ran"] is False
    assert "SOFTWARE_EMULATED_BIT_EXACT" in manifest["receipt"]["provenance_legend"]
    assert "AM020_UG1295_CYCLE_MODEL" in manifest["receipt"]["provenance_legend"]
    assert manifest["torrance_verification"]["provenance"] == "SOFTWARE_EMULATED_BIT_EXACT"
    assert all(r["provenance"] == "AM020_UG1295_CYCLE_MODEL" for r in manifest["ve2302_recommended_grid_table"])
