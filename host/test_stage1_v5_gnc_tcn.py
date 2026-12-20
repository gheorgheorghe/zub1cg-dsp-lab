"""Stage 1 v5 CI Unit & Regression Tests:
  1. PL INT8 TCN RTL generator (emit_systemverilog): catches f-string/syntax typos,
     verifies +32 rounding is folded once into b_rom (guarding against the Vivado
     2024.2 DSP48E2 .RND per-MAC retiming bug!), and lints generated SV with Verilator.
  2. Closed-Loop 6-DOF GNC Plant (host/gnc_closed_loop.py): verifies gyro drift
     physically steers the vehicle (Tactical+TRN pinpoint touchdown vs. Consumer crash).
  3. Tightly-Coupled SWIR Star-Tracker (host/celestial_star_nav.py): verifies
     diffraction-limited lock under tactical jitter vs. smear-induced lock loss under
     Consumer MEMS jitter, plus SO(3) attitude correction inside StreamingNavFilter.
  4. Live-Silicon MC Capture Decoder Signature (host/run_lunar_gnc_mc_silicon.py):
     exercises capture_live_silicon_gyro_residuals() with a mock transport so
     decode_hw_frames() call-signature regressions are caught offline in CI!
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from host.celestial_star_nav import CelestialStarTracker
from host.imu_live_web import StreamingNavFilter, _build_effective_tier_cfg, build_lunar_lander_truth
from host.run_lunar_gnc_mc_silicon import (
    capture_live_silicon_gyro_residuals,
    run_mc_regime,
)
from host.train_export_pl_tcn_int8 import C_HID, C_IN, emit_systemverilog

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeZUBoardClient:
    """Minimal fake ZUBoardTransport that records register writes and returns valid 8-word frames."""

    def __init__(self) -> None:
        self.regs: dict[int, int] = {}

    def reg_write(self, addr: int, val: int) -> None:
        self.regs[addr] = int(val) & 0xFFFFFFFF

    def reg_read(self, addr: int) -> int:
        return self.regs.get(addr, 0)

    def capture_words(self, n_words: int) -> np.ndarray:
        return np.zeros(n_words, dtype="<u4")

    def dma_stream(self, tx_words: np.ndarray, rx_words: int) -> np.ndarray:
        assert tx_words.dtype == np.dtype("<u4")
        # Return zeroed 8-word frames (decodes cleanly to ~0 dps rate residual)
        return np.zeros(rx_words, dtype="<u4")


def test_tcn_emit_systemverilog_syntax_rnd_guard_and_verilator_lint(tmp_path: Path) -> None:
    """Regression test for train_export_pl_tcn_int8.emit_systemverilog() & Vivado DSP48E2 RND guard."""
    rng = np.random.default_rng(7)
    q = {
        "w1": rng.integers(-40, 40, size=(C_HID, C_IN, 3), dtype=np.int8),
        "b1": rng.integers(-4000, 4000, size=(C_HID,), dtype=np.int32),
        "w2": rng.integers(-40, 40, size=(C_HID, C_HID, 3), dtype=np.int8),
        "b2": rng.integers(-4000, 4000, size=(C_HID,), dtype=np.int32),
        "w3": rng.integers(-40, 40, size=(C_HID, C_HID, 3), dtype=np.int8),
        "b3": rng.integers(-4000, 4000, size=(C_HID,), dtype=np.int32),
        "wh": rng.integers(-40, 40, size=(C_HID,), dtype=np.int8),
        "bh": np.array([-3825], dtype=np.int32),
    }
    sv_out = tmp_path / "mems_tcn_hyst_int8.sv"
    emit_systemverilog(q, sv_out)
    text = sv_out.read_text()

    # 1. No post-accumulator `+ 32'sd32` (must fold +32 once into b_rom so Vivado never infers DSP48E2.RND!)
    assert "(acc_reg + 32'sd32)" not in text
    assert "(wb_acc_r + 32'sd32)" not in text
    assert "shifted_val = wb_acc_r >>> 6;" in text

    # 2. Verify head bias bh[0] = -3825 had +32 folded in -> -3793
    assert "5'd24: b_rom = -32'sd3793;" in text

    # 3. Verify no raw SystemVerilog unsigned width-casts on signed MAC operands remain
    assert "24'(act_sel_r)" not in text
    assert "24'(w_rom_r)" not in text
    assert "32'(mac_prod_r)" not in text

    # 4. Also verify the checked-in production RTL maintains the exact same Vivado RND invariant!
    prod_rtl = (REPO_ROOT / "rtl" / "mems_hil" / "mems_tcn_hyst_int8.sv").read_text()
    assert "(acc_reg + 32'sd32)" not in prod_rtl
    assert "(wb_acc_r + 32'sd32)" not in prod_rtl
    assert "shifted_val = wb_acc_r >>> 6;" in prod_rtl
    assert re.search(r"5'd24:\s*b_rom\s*=\s*-32'sd3793;", prod_rtl) is not None

    # 5. If Verilator is installed (CI & local), lint the freshly emitted RTL cleanly with -Wall
    if shutil.which("verilator"):
        res = subprocess.run(
            ["verilator", "--lint-only", "-Wall", "--sv", "--top-module", "mems_tcn_hyst_int8", str(sv_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Verilator lint failed on emitted SV:\n{res.stderr}"


def test_pl_tcn_golden_vectors_integrity() -> None:
    """Verify the 70-step thermal-cycle golden vectors preserve >=98% cancellation and 500 mdph quantum."""
    vec_path = REPO_ROOT / "sim" / "pl_tcn_int8_vectors.json"
    v = json.loads(vec_path.read_text())
    assert len(v["dT_cycle_q8"]) == 70
    assert len(v["expected_mdph"]) == 70
    assert v["cycle_cancellation_pct"] >= 98.0
    assert all(val % 500 == 0 for val in v["expected_mdph"])


def test_celestial_star_tracker_lock_vs_smear_and_eskf_update() -> None:
    """SWIR star-tracker locks at tactical jitter, drops out on Consumer MEMS smear, and pulls ESKF error down."""
    st = CelestialStarTracker(seed=42)
    R_true = Rotation.from_euler("xyz", [5.0, -3.0, 22.0], degrees=True).as_matrix()

    # Tactical MEMS rate residual (~0.0005 dps) -> diffraction-limited lock
    obs_tac = st.observe(R_true, gyro_rate_rms_dps=0.0005, slew_rate_dps=1.0)
    assert obs_tac["locked"] is True
    tel_tac = obs_tac["telemetry"]
    assert tel_tac["stars_tracked"] >= 12
    assert tel_tac["fwhm_eff_px"] < 2.0
    assert tel_tac["nea_cross_arcsec"] < 3.0

    # Consumer MEMS smear (~0.18 dps) -> severe PSF broadening & lock loss
    obs_con = st.observe(R_true, gyro_rate_rms_dps=0.18, slew_rate_dps=1.0)
    assert obs_con["locked"] is False
    assert obs_con["telemetry"]["fwhm_eff_px"] > 10.0

    # Verify tightly-coupled ESKF celestial update reduces an injected ~2.0 deg attitude perturbation
    p0 = np.array([0.0, 0.0, 100.0])
    v0 = np.zeros(3)
    R_err = R_true @ Rotation.from_euler("xyz", [1.5, -1.2, 0.8], degrees=True).as_matrix()
    nav = StreamingNavFilter("lunar_lander", p0, v0, R_err, "stage1_v4_selfcal")
    err_before = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_true.T @ nav.R).as_rotvec())))
    f_b = R_true.T @ np.array([0.0, 0.0, 1.622])
    eff_tier, _ = _build_effective_tier_cfg("stage1_v4_selfcal", {})
    nav.step(
        0.1,
        np.zeros(3),
        f_b,
        "eskf_ai",
        eff_tier,
        None,
        None,
        None,
        False,
        p0,
        obs_tac["R_meas"],
        obs_tac["sig_rad"],
    )
    err_after = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_true.T @ nav.R).as_rotvec())))
    assert err_after < 0.25 * err_before


def test_gnc_closed_loop_tactical_trn_vs_consumer_crash() -> None:
    """Closed-loop 6-DOF Shackleton descent lands pinpoint with Tactical+TRN and crashes with Consumer MEMS."""
    tr = build_lunar_lander_truth(duration_s=240.0, fs_hz=10.0)
    n_steps = len(tr["t"])

    # 1 shot Tactical + TRN (low residual noise)
    rng = np.random.default_rng(123)
    res_tac = rng.normal(0.0, 0.0004, size=(1, n_steps, 3))
    out_tac = run_mc_regime(tr, res_tac, "stage1_v4_selfcal", use_trn=True, use_celestial=False, seed_base=100)
    assert out_tac["success_count"] == 1
    assert out_tac["cep50_emp_m"] < 5.0
    assert out_tac["mean_impact_speed_mps"] < 1.5

    # 1 shot Consumer MEMS + Crater Shadow (large bias & ARW -> physical off-pad crash)
    res_con = rng.normal(0.08, 0.04, size=(1, n_steps, 3))
    out_con = run_mc_regime(tr, res_con, "consumer_mems", use_trn=False, use_celestial=False, seed_base=200)
    assert out_con["success_count"] == 0
    assert out_con["cep50_emp_m"] > 200.0


def test_live_silicon_capture_helper_decode_hw_frames_signature() -> None:
    """Regression guard: exercise capture_live_silicon_gyro_residuals() against decode_hw_frames()."""
    fake_client = _FakeZUBoardClient()
    arr, meta = capture_live_silicon_gyro_residuals(fake_client, "stage1_v4_selfcal", n_runs=1, n_steps=120)
    assert arr.shape == (1, 120, 3)
    assert np.all(np.isfinite(arr))
    assert meta["source"] == "live_zuboard_1cg_silicon"
    assert meta["frames_captured"] == 240
    assert meta["boxcar_log2"] == 11  # default 250 kHz FTRT -> decim=2500 -> floor(log2(2500)) = 11

    _, meta_1m = capture_live_silicon_gyro_residuals(
        fake_client, "stage1_v4_selfcal", n_runs=1, n_steps=120, fs_hil_hz=1_000_000.0
    )
    assert meta_1m["boxcar_log2"] == 13
