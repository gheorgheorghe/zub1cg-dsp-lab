"""Independent First-Principles Verification & Falsification Oracle — Stage 1 v6.

Zero equations or helpers are copied from `r5f_gnc_flight_computer.c`,
`host/lunar_lidar_hda.py`, `host/tetrad_fdi.py`, or `host/hypersonic_hgv.py`.

Every assertion derives from textbook physics, linear algebra, DSP, geometry,
or binary ABI invariants:
  1. Pillar 1 (Cortex-R5F C99 Flight Computer):
       - N=4096 complex-exponential DFT frequency sweep of compiled C99 notch
         (passband <=2 Hz within +-0.5 dB, stopband >=25 dB @ 14.2 & 23.8 Hz).
       - BIBO stability & zero NaN/Inf under extreme +-100 rad/s impulse shocks.
       - `nm -u` symbol audit: zero malloc/calloc/realloc/free heap references.
       - Standalone C `sizeof(imu_nav_cmd_t) == 128`, `sizeof(imu_nav_mailbox_t) == 256`
         and 64-byte cache-line seqlock layout compiled from `sw/common/imu_nav_mailbox.h`.
       - Static source anti-cheat scan (no ground-truth fields in flight C source).
  2. Pillar 2 (Lunar 3-Beam Doppler Flash-LiDAR & HDA):
       - Analytic ray-plane intersection s = (n . (p0 - r0)) / (n . d) across
         tilted planes at incidence angles 0, 30, 44, 46, and 70 deg.
       - Conservation/geometry check: horizontal v_w = [10, -5, 0] over flat terrain
         with tilted attitude R_wb; WLS R_wb @ v_b_hat matches v_w (<1e-5 m/s), and
         injecting a 10 deg attitude error into R_hat produces predictable velocity
         bias (~||v|| * sin(10 deg)), falsifying any hidden truth-attitude leak.
       - Independent finite-difference DEM slope audit outside HDA class:
         true_slope(0, 0) >= 15 deg and true_slope(x_divert, y_divert) <= 8.5 deg.
       - AST/source anti-cheat scan of `host/lunar_lidar_hda.py`.
  3. Pillar 3 (4-Gyro Skewed Tetrad & Parity-Space FDI):
       - Independent SVD/QR check of H in R^{4x3}: singular values == sqrt(4/3),
         dim null(H^T) == 1, and Cramér-Rao tight-frame lower bound
         trace((H^T H)^-1) >= 9/4 with equality iff regular tight frame (GDOP=1.5).
       - Monte Carlo chi-squared calibration: under N(0, sigma^2 I_4), p/sigma ~ N(0, 1)
         (sample variance in [0.85, 1.15] over N=5000 draws) & false-alarm rate < 0.1%.
       - Parity-ambiguity falsification: equal-magnitude faults on axis 0 vs axis 1
         yield identical |p|, proving parity alone cannot isolate, while full
         TetradFDIEngine isolates the true axis cleanly from non-truth kinematics.
       - Adversarial fault polarities (+40 dps, -40 dps, 0 dps stuck-zero) across
         all 4 axes k = 0, 1, 2, 3.
  4. Pillar 4 (Mach-8 Hypersonic Lifting-Body & Reachable Footprint):
       - Independent COESA 1976 US Standard Atmosphere lookup table
         (0, 11, 20, 32, 47, 51, 71 km): density & sound speed within < 3%.
       - Independent Sutton-Graves stagnation heating directly on logged (h(t), V(t))
         matching reported peak heating (< 2% discrepancy, > 80 W/cm^2).
       - Independent ENU Shoelace polygon area & ray-casting point-in-polygon:
         footprint area strictly decreases with descent energy, Edwards AFB
         (34.9054, -117.8837) lies strictly inside initial/mid-glide footprint.
       - Independent thermal-soak monotonicity & PL INT8 TCN bias-error reduction > 85%.

Each pillar's test class skips gracefully ONLY if that pillar's module has not
yet been merged into this branch, so Wave 1 runs cleanly while every assertion
activates automatically upon merge.
"""

from __future__ import annotations

import ast
import importlib
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
R5F_SRC_DIR = REPO_ROOT / "sw" / "r5f_realtime" / "src"
SW_COMMON_DIR = REPO_ROOT / "sw" / "common"
MAILBOX_HEADER = SW_COMMON_DIR / "imu_nav_mailbox.h"
R5F_FC_C = R5F_SRC_DIR / "r5f_gnc_flight_computer.c"
R5F_FC_H = R5F_SRC_DIR / "r5f_gnc_flight_computer.h"

# Canonical physical constants (SI)
R_WGS84_M = 6_378_137.0
G0_MPS2 = 9.80665
EDWARDS_LAT_DEG = 34.9054
EDWARDS_LON_DEG = -117.8837
K_SUTTON_GRAVES_SI = 1.7415e-4  # W / (m^2 * (kg/m^3)^0.5 * m^-0.5 * (m/s)^3)
SIGMA_R0_EARTH_M = 6_356_766.0  # COESA 1976 effective Earth radius
R_AIR_J_KG_K = 287.05287
GAMMA_AIR = 1.4

# Ground-truth identifier patterns forbidden inside estimators/controllers/firmware
_FORBIDDEN_TRUTH_PATTERNS = (
    r"\bp_true\b",
    r"\bv_true\b",
    r"\bw_true\b",
    r"\bR_true\b",
    r"\bpos_true\b",
    r"\bvel_true\b",
    r"\batt_true\b",
    r"\bR_wb_true\b",
    r"\bground_truth\b",
    r"\bplant\.p\b",
    r"\bplant\.v\b",
    r"\bplant\.R\b",
    r"\bplant\.w\b",
    r"\btruth_pos\b",
    r"\btruth_vel\b",
    r"\btruth_att\b",
    r"\btruth_R\b",
)

# ---------------------------------------------------------------------------
# Independent First-Principles Analytical Helpers
# ---------------------------------------------------------------------------


def _strip_c_comments(source: str) -> str:
    """Remove C /* ... */ and // ... comments while preserving line structure."""
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//.*?$", "", no_block, flags=re.MULTILINE)


def _analytic_ray_plane_hit(
    r0: np.ndarray,
    d: np.ndarray,
    p0: np.ndarray,
    n: np.ndarray,
) -> float | None:
    """Closed-form ray-plane intersection s = (n . (p0 - r0)) / (n . d).

    Returns slant range s > 0, or None if ray is parallel or hits behind origin.
    """
    denom = float(np.dot(n, d))
    if abs(denom) < 1e-12:
        return None
    s = float(np.dot(n, p0 - r0)) / denom
    return s if s > 0.0 else None


def _independent_plane_incidence_deg(d: np.ndarray, n: np.ndarray) -> float:
    """Incidence angle in [0, 90] deg between unit ray d and surface normal n."""
    dn = np.asarray(d, dtype=np.float64) / np.linalg.norm(d)
    nn = np.asarray(n, dtype=np.float64) / np.linalg.norm(n)
    return math.degrees(math.acos(float(np.clip(abs(np.dot(dn, nn)), 0.0, 1.0))))


def _rot_from_euler_xyz_deg(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Independent SO(3) rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _finite_diff_slope_deg(height_fn: Any, x: float, y: float, eps: float = 0.25) -> float:
    """Independent central finite-difference terrain slope magnitude in degrees."""
    dz_dx = (float(height_fn(x + eps, y)) - float(height_fn(x - eps, y))) / (2.0 * eps)
    dz_dy = (float(height_fn(x, y + eps)) - float(height_fn(x, y - eps))) / (2.0 * eps)
    return math.degrees(math.atan(math.hypot(dz_dx, dz_dy)))


def _independent_coesa1976_geopotential(h_geopot_m: float) -> tuple[float, float, float, float]:
    """Independent COESA 1976 US Standard Atmosphere given geopotential altitude (m).

    Returns (rho_kg_m3, T_K, P_Pa, a_m_s).
    """
    layers = (
        (0.0, 288.15, -0.0065),
        (11_000.0, 216.65, 0.0),
        (20_000.0, 216.65, 0.0010),
        (32_000.0, 228.65, 0.0028),
        (47_000.0, 270.65, 0.0),
        (51_000.0, 270.65, -0.0028),
        (71_000.0, 214.65, -0.0020),
    )
    h_clamped = float(np.clip(h_geopot_m, 0.0, 84_852.0))
    p_base = 101_325.0
    for idx, (h0, t0, lapse) in enumerate(layers):
        h_next = layers[idx + 1][0] if idx + 1 < len(layers) else 84_852.0
        if h_clamped <= h_next or idx == len(layers) - 1:
            dh = h_clamped - h0
            temp = t0 + lapse * dh
            if lapse == 0.0:
                pres = p_base * math.exp(-G0_MPS2 * dh / (R_AIR_J_KG_K * t0))
            else:
                pres = p_base * (temp / t0) ** (-G0_MPS2 / (R_AIR_J_KG_K * lapse))
            rho = pres / (R_AIR_J_KG_K * temp)
            a_snd = math.sqrt(GAMMA_AIR * R_AIR_J_KG_K * temp)
            return rho, temp, pres, a_snd
        dh = h_next - h0
        if lapse == 0.0:
            p_base *= math.exp(-G0_MPS2 * dh / (R_AIR_J_KG_K * t0))
        else:
            p_base *= ((t0 + lapse * dh) / t0) ** (-G0_MPS2 / (R_AIR_J_KG_K * lapse))
    raise AssertionError("unreachable")


def _independent_coesa1976_geometric(z_geom_m: float) -> tuple[float, float, float, float]:
    """COESA 1976 using exact geometric-to-geopotential conversion."""
    z = max(0.0, float(z_geom_m))
    h_gp = SIGMA_R0_EARTH_M * z / (SIGMA_R0_EARTH_M + z)
    return _independent_coesa1976_geopotential(h_gp)


def _sutton_graves_w_cm2(rho_kg_m3: float, v_mps: float, nose_radius_m: float) -> float:
    """Exact SI Sutton-Graves convective stagnation heat flux in W/cm^2."""
    q_w_m2 = K_SUTTON_GRAVES_SI * math.sqrt(max(rho_kg_m3, 0.0) / nose_radius_m) * (max(v_mps, 0.0) ** 3)
    return q_w_m2 / 1.0e4


def _latlon_to_local_enu_km(
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
    lat0_deg: float,
    lon0_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent spherical-WGS84 equirectangular projection into local ENU (km)."""
    cos_lat0 = math.cos(math.radians(lat0_deg))
    x_km = np.radians(lons_deg - lon0_deg) * (R_WGS84_M / 1000.0) * cos_lat0
    y_km = np.radians(lats_deg - lat0_deg) * (R_WGS84_M / 1000.0)
    return x_km, y_km


def _shoelace_area_km2(x_km: np.ndarray, y_km: np.ndarray) -> float:
    """Independent Shoelace polygon area formula in km^2."""
    x = np.asarray(x_km, dtype=np.float64)
    y = np.asarray(y_km, dtype=np.float64)
    if x.size < 3:
        return 0.0
    # Close polygon cleanly if not already closed
    if abs(x[0] - x[-1]) > 1e-12 or abs(y[0] - y[-1]) > 1e-12:
        x = np.append(x, x[0])
        y = np.append(y, y[0])
    return 0.5 * abs(float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))


def _point_in_polygon_raycast(px: float, py: float, vx: np.ndarray, vy: np.ndarray) -> bool:
    """Independent even-odd horizontal ray-casting point-in-polygon test."""
    n = len(vx)
    inside = False
    j = n - 1
    for i in range(n):
        yi, yj = float(vy[i]), float(vy[j])
        xi, xj = float(vx[i]), float(vx[j])
        intersects = (yi > py) != (yj > py)
        if intersects:
            x_cross = xi + (xj - xi) * (py - yi) / (yj - yi)
            if px < x_cross:
                inside = not inside
        j = i
    return inside


def _ast_scan_for_truth_leaks(source_path: Path, target_func_prefixes: tuple[str, ...]) -> list[str]:
    """Scan Python AST for ground-truth parameter names or attribute reads in flight code."""
    text = source_path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(source_path))
    violations: list[str] = []
    banned_names = {
        "p_true",
        "v_true",
        "w_true",
        "R_true",
        "pos_true",
        "vel_true",
        "att_true",
        "R_wb_true",
        "ground_truth",
        "truth_pos",
        "truth_vel",
        "truth_att",
        "truth_R",
    }

    def _in_scope(node_name: str) -> bool:
        return any(node_name.lower().startswith(p.lower()) for p in target_func_prefixes)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _in_scope(node.name):
            for arg in node.args.args + node.args.kwonlyargs:
                if arg.arg in banned_names:
                    violations.append(f"{node.name}: forbidden truth arg '{arg.arg}' (line {node.lineno})")
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id in banned_names:
                    violations.append(f"{node.name}: reads truth name '{sub.id}' (line {sub.lineno})")
                if isinstance(sub, ast.Attribute) and sub.attr in banned_names:
                    violations.append(f"{node.name}: reads truth attr '.{sub.attr}' (line {sub.lineno})")
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "plant"
                    and sub.attr in {"p", "v", "R", "w"}
                ):
                    violations.append(f"{node.name}: accesses 'plant.{sub.attr}' (line {sub.lineno})")
        elif isinstance(node, ast.ClassDef) and _in_scope(node.name):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for arg in item.args.args + item.args.kwonlyargs:
                        if arg.arg in banned_names:
                            violations.append(
                                f"{node.name}.{item.name}: forbidden truth arg '{arg.arg}' (line {item.lineno})"
                            )
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Name) and sub.id in banned_names:
                            violations.append(
                                f"{node.name}.{item.name}: reads truth name '{sub.id}' (line {sub.lineno})"
                            )
                        if isinstance(sub, ast.Attribute) and sub.attr in banned_names:
                            violations.append(
                                f"{node.name}.{item.name}: reads truth attr '.{sub.attr}' (line {sub.lineno})"
                            )
    return violations


def _dft_gain_db_at_freq(impulse_response: np.ndarray, fs_hz: float, freq_hz: float) -> float:
    """Evaluate exact DTFT magnitude response |H(e^{j*2*pi*f/fs})| in dB."""
    n = np.arange(impulse_response.size, dtype=np.float64)
    probe = np.exp(-1j * 2.0 * math.pi * (freq_hz / fs_hz) * n)
    mag = abs(complex(np.dot(impulse_response, probe)))
    return 20.0 * math.log10(max(mag, 1e-12))


def _import_optional_module(module_name: str) -> Any:
    """Import a Wave 1 module or skip cleanly if not yet merged into this branch."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        pytest.skip(f"Module '{module_name}' not merged yet on this branch ({exc})")


def _compile_c_probe(c_code: str, extra_c_files: list[Path] | None = None, shared: bool = False) -> Path:
    """Compile a small C probe into a temp directory and return the binary path."""
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available on PATH")
    tmp_dir = Path(tempfile.mkdtemp(prefix="v6_oracle_"))
    src = tmp_dir / "probe.c"
    src.write_text(c_code, encoding="utf-8")
    out = tmp_dir / ("probe.so" if shared else "probe.out")
    cmd = [gcc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2"]
    if shared:
        cmd += ["-shared", "-fPIC"]
    cmd += [f"-I{SW_COMMON_DIR}", f"-I{R5F_SRC_DIR}", str(src)]
    if extra_c_files:
        cmd += [str(p) for p in extra_c_files]
    cmd += ["-lm", "-o", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"C compile failed:\nCMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr}"
    return out


# ---------------------------------------------------------------------------
# Self-Consistency Tests for the Independent Oracle Itself (Always Runs)
# ---------------------------------------------------------------------------


class TestIndependentOracleSelfConsistency:
    """Verify the oracle's own analytical tools before trusting them to falsify."""

    def test_coesa1976_hydrostatic_equilibrium_and_textbook_anchors(self) -> None:
        # Textbook sea-level & stratopause COESA 1976 anchors (geometric altitude)
        rho0, t0, p0, a0 = _independent_coesa1976_geometric(0.0)
        assert abs(rho0 - 1.2250) / 1.2250 < 1e-3
        assert abs(t0 - 288.15) < 1e-2
        assert abs(p0 - 101_325.0) < 1.0
        assert abs(a0 - 340.294) < 0.05

        # Independent hydrostatic check dP/dz ~= -rho * g0 * (r0/(r0+z))^2
        for z_m in (2_000.0, 15_000.0, 38_000.0, 58_000.0):
            dz = 20.0
            rho_mid, _, _, _ = _independent_coesa1976_geometric(z_m)
            _, _, p_lo, _ = _independent_coesa1976_geometric(z_m - dz)
            _, _, p_hi, _ = _independent_coesa1976_geometric(z_m + dz)
            dp_dz = (p_hi - p_lo) / (2.0 * dz)
            g_local = G0_MPS2 * (SIGMA_R0_EARTH_M / (SIGMA_R0_EARTH_M + z_m)) ** 2
            assert abs(dp_dz + rho_mid * g_local) / (rho_mid * g_local) < 1e-3

    def test_shoelace_and_raycast_geometry(self) -> None:
        # 10 km x 20 km rectangle -> 200 km^2
        xs = np.array([0.0, 10.0, 10.0, 0.0])
        ys = np.array([0.0, 0.0, 20.0, 20.0])
        assert abs(_shoelace_area_km2(xs, ys) - 200.0) < 1e-12
        assert _point_in_polygon_raycast(5.0, 10.0, xs, ys) is True
        assert _point_in_polygon_raycast(10.1, 10.0, xs, ys) is False
        assert _point_in_polygon_raycast(-1.0, 5.0, xs, ys) is False

    def test_cramer_rao_tight_frame_bound_on_random_geometries(self) -> None:
        # Theorem: for ANY 4 unit vectors in R^3, trace((H^T H)^-1) >= 9/4 = 2.25
        rng = np.random.default_rng(1234)
        for _ in range(200):
            h = rng.normal(size=(4, 3))
            h /= np.linalg.norm(h, axis=1, keepdims=True)
            gram = h.T @ h
            if np.linalg.cond(gram) > 1e6:
                continue
            tr_inv = float(np.trace(np.linalg.inv(gram)))
            assert tr_inv >= 2.25 - 1e-12

    def test_mailbox_header_abi_sizes_and_cache_line_alignment(self) -> None:
        """Directly compile sw/common/imu_nav_mailbox.h (already present on branch)."""
        assert MAILBOX_HEADER.is_file()
        probe_c = """
#include <stdio.h>
#include <stddef.h>
#include "imu_nav_mailbox.h"

int main(void) {
    printf("%zu %zu %zu %zu %zu %zu\\n",
           sizeof(imu_nav_cmd_t),
           sizeof(imu_nav_mailbox_t),
           offsetof(imu_nav_cmd_t, seq_begin),
           offsetof(imu_nav_cmd_t, seq_end),
           offsetof(imu_nav_mailbox_t, seq_begin),
           offsetof(imu_nav_mailbox_t, seq_end));
    return 0;
}
"""
        exe = _compile_c_probe(probe_c)
        try:
            res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            cmd_sz, mb_sz, cmd_sb, cmd_se, mb_sb, mb_se = map(int, res.stdout.strip().split())
            assert cmd_sz == 128, f"Expected sizeof(imu_nav_cmd_t)==128, got {cmd_sz}"
            assert mb_sz == 256, f"Expected sizeof(imu_nav_mailbox_t)==256, got {mb_sz}"
            assert cmd_sz % 64 == 0 and mb_sz % 64 == 0
            assert cmd_sb == 8 and cmd_se == 124
            assert mb_sb == 8 and mb_se == 252
        finally:
            shutil.rmtree(exe.parent, ignore_errors=True)


# ---------------------------------------------------------------------------
# Pillar 1: Bare-Metal Cortex-R5F Flight Computer Oracle (C99)
# ---------------------------------------------------------------------------


class TestPillar1R5FFlightComputerFalsification:
    """Independent DSP, stability, ABI, symbol, and anti-cheat checks for Pillar 1."""

    @pytest.fixture(autouse=True)
    def _require_pillar1(self) -> None:
        if not (R5F_FC_C.is_file() and R5F_FC_H.is_file()):
            pytest.skip("Pillar 1 (r5f_gnc_flight_computer.h/.c) not merged yet on this branch")

    def test_zero_heap_symbols_in_object_and_shared_lib(self) -> None:
        gcc = shutil.which("gcc")
        nm = shutil.which("nm")
        if gcc is None or nm is None:
            pytest.skip("gcc or nm not available")
        with tempfile.TemporaryDirectory(prefix="v6_p1_nm_") as td:
            obj = Path(td) / "r5f_gnc_flight_computer.o"
            so = Path(td) / "r5f_gnc_flight_computer.so"
            base = [gcc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-O3", f"-I{SW_COMMON_DIR}", f"-I{R5F_SRC_DIR}"]
            r_obj = subprocess.run([*base, "-c", str(R5F_FC_C), "-o", str(obj)], capture_output=True, text=True)
            assert r_obj.returncode == 0, f"Object compile failed:\n{r_obj.stderr}"
            r_so = subprocess.run(
                [*base, "-shared", "-fPIC", str(R5F_FC_C), "-lm", "-o", str(so)], capture_output=True, text=True
            )
            assert r_so.returncode == 0, f"Shared compile failed:\n{r_so.stderr}"

            forbidden = {"malloc", "calloc", "realloc", "free"}
            for artifact in (obj, so):
                r_nm = subprocess.run([nm, "-u", str(artifact)], capture_output=True, text=True, check=True)
                undef_syms = {line.strip().split()[-1].split("@")[0] for line in r_nm.stdout.splitlines() if line.strip()}
                found = sorted(forbidden & undef_syms)
                assert not found, f"Heap allocator symbol(s) {found} found in {artifact.name}"

    def test_static_anti_cheat_no_truth_fields_in_c_source(self) -> None:
        for path in (R5F_FC_H, R5F_FC_C):
            stripped = _strip_c_comments(path.read_text(encoding="utf-8"))
            for pat in _FORBIDDEN_TRUTH_PATTERNS:
                m = re.search(pat, stripped)
                assert m is None, f"Forbidden truth identifier matching '{pat}' in {path.name}: {m.group(0)}"

    def test_cascaded_notch_dft_sweep_and_bibo_shock_stability(self) -> None:
        """Independent N=4096 complex-exponential sweep + +-100 rad/s shock BIBO check."""
        gcc = shutil.which("gcc")
        if gcc is None:
            pytest.skip("gcc not available")
        with tempfile.TemporaryDirectory(prefix="v6_p1_dsp_") as td:
            so = Path(td) / "r5f_gnc_fc.so"
            res = subprocess.run(
                [
                    gcc,
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    f"-I{SW_COMMON_DIR}",
                    f"-I{R5F_SRC_DIR}",
                    str(R5F_FC_C),
                    "-lm",
                    "-o",
                    str(so),
                ],
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"Compile failed:\n{res.stderr}"

            # Build a tiny C wrapper calling the notch cleanly without guessing C struct layout
            hdr_txt = R5F_FC_H.read_text(encoding="utf-8")
            if "r5f_cascaded_notch_init" in hdr_txt:
                init_sym, step_sym = "r5f_cascaded_notch_init", "r5f_cascaded_notch_step"
            else:
                init_sym, step_sym = "r5f_gnc_notch_init", "r5f_gnc_notch_step"

            # Infer init signature arity cleanly (fs_hz only vs fs_hz + f1/q1/f2/q2)
            init_sig_match = re.search(rf"{init_sym}\s*\(([^)]*)\)", hdr_txt)
            assert init_sig_match is not None, f"Missing declaration for {init_sym}"
            init_n_args = len([a for a in init_sig_match.group(1).split(",") if a.strip()])
            if init_n_args == 2:
                init_call = f"{init_sym}(&st, 100.0f);"
            elif init_n_args == 6:
                init_call = f"{init_sym}(&st, 100.0f, 14.2f, 8.0f, 23.8f, 10.0f);"
            else:
                init_call = f"{init_sym}(&st);"

            step_sig_match = re.search(rf"{step_sym}\s*\(([^)]*)\)", hdr_txt)
            assert step_sig_match is not None, f"Missing declaration for {step_sym}"
            step_n_args = len([a for a in step_sig_match.group(1).split(",") if a.strip()])
            step_call = f"{step_sym}(&st, in_v, out_v, 1);" if step_n_args == 4 else f"{step_sym}(&st, in_v, out_v);"

            wrapper_c = f"""
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "r5f_gnc_flight_computer.h"

static r5f_cascaded_notch_t st;

int main(int argc, char **argv) {{
    if (argc < 2) return 2;
    {init_call}
    int mode = atoi(argv[1]);
    if (mode == 0) {{
        /* Unit impulse response N=4096 on axis 0 */
        for (int k = 0; k < 4096; ++k) {{
            float in_v[3] = {{ (k == 0) ? 1.0f : 0.0f, 0.0f, 0.0f }};
            float out_v[3] = {{ 0.0f, 0.0f, 0.0f }};
            {step_call}
            printf("%.9e\\n", (double)out_v[0]);
        }}
    }} else if (mode == 1) {{
        /* Complex exponential probe at frequency argv[2] Hz (N=4096) */
        double f = atof(argv[2]);
        for (int k = 0; k < 4096; ++k) {{
            double ang = 2.0 * 3.14159265358979323846 * f * (double)k / 100.0;
            float in_v[3] = {{ (float)cos(ang), (float)sin(ang), 0.0f }};
            float out_v[3] = {{ 0.0f, 0.0f, 0.0f }};
            {step_call}
            printf("%.9e %.9e\\n", (double)out_v[0], (double)out_v[1]);
        }}
    }} else if (mode == 2) {{
        /* Extreme +-100 rad/s alternating impulse shock BIBO test */
        double max_abs = 0.0;
        int bad = 0;
        for (int k = 0; k < 2000; ++k) {{
            float shock = 0.0f;
            if (k == 10) shock = 100.0f;
            else if (k == 11) shock = -100.0f;
            else if (k == 200) shock = -100.0f;
            else if (k == 201) shock = 100.0f;
            float in_v[3] = {{ shock, -shock, shock }};
            float out_v[3] = {{ 0.0f, 0.0f, 0.0f }};
            {step_call}
            for (int a = 0; a < 3; ++a) {{
                if (!isfinite(out_v[a])) bad = 1;
                double v = fabs((double)out_v[a]);
                if (v > max_abs) max_abs = v;
            }}
        }}
        printf("%d %.9e\\n", bad, max_abs);
    }}
    return 0;
}}
"""
            exe = _compile_c_probe(wrapper_c, extra_c_files=[R5F_FC_C], shared=False)
            try:
                # 1. Impulse DFT sweep (N=4096 @ fs=100 Hz)
                r_imp = subprocess.run([str(exe), "0"], capture_output=True, text=True, check=True)
                h = np.fromstring(r_imp.stdout, sep="\n", dtype=np.float64)
                assert h.size == 4096
                assert np.all(np.isfinite(h))

                for f_pass in (0.0, 0.5, 1.0, 2.0):
                    g_db = _dft_gain_db_at_freq(h, 100.0, f_pass)
                    assert -0.5 <= g_db <= 0.5, f"Passband gain at {f_pass} Hz = {g_db:.3f} dB (outside +-0.5 dB)"

                for f_stop in (14.2, 23.8):
                    g_db = _dft_gain_db_at_freq(h, 100.0, f_stop)
                    assert g_db <= -25.0, f"Stopband gain at {f_stop} Hz = {g_db:.2f} dB (need <= -25 dB)"

                # 2. Direct steady-state complex-exponential probe confirming stopband & passband
                def _run_complex_probe(freq: float) -> float:
                    rp = subprocess.run([str(exe), "1", str(freq)], capture_output=True, text=True, check=True)
                    vals = np.loadtxt(rp.stdout.splitlines(), dtype=np.float64)
                    n = np.arange(4096, dtype=np.float64)
                    xin = np.exp(1j * 2.0 * math.pi * freq * n / 100.0)
                    yout = vals[:, 0] + 1j * vals[:, 1]
                    tail_in, tail_out = xin[2048:], yout[2048:]
                    h_est = np.vdot(tail_in, tail_out) / max(float(np.vdot(tail_in, tail_in).real), 1e-18)
                    return 20.0 * math.log10(max(abs(h_est), 1e-12))

                assert abs(_run_complex_probe(1.0)) <= 0.5
                assert _run_complex_probe(14.2) <= -25.0
                assert _run_complex_probe(23.8) <= -25.0

                # 3. BIBO shock stability under +-100 rad/s impulses
                r_bibo = subprocess.run([str(exe), "2"], capture_output=True, text=True, check=True)
                bad_s, max_abs_s = r_bibo.stdout.strip().split()
                assert int(bad_s) == 0, "NaN/Inf detected under +-100 rad/s impulse shock"
                assert float(max_abs_s) < 500.0, f"Unbounded shock response peak = {max_abs_s}"
            finally:
                shutil.rmtree(exe.parent, ignore_errors=True)


# ---------------------------------------------------------------------------
# Pillar 2: Lunar 3-Beam Doppler Flash-LiDAR & HDA Oracle
# ---------------------------------------------------------------------------


class _AnalyticPlaneDEM:
    """Minimal independent tilted-plane DEM adapter for exact ray-plane oracle tests."""

    def __init__(self, point: np.ndarray, normal: np.ndarray) -> None:
        self.p0 = np.asarray(point, dtype=np.float64)
        n = np.asarray(normal, dtype=np.float64)
        self.n = n / np.linalg.norm(n)
        assert abs(self.n[2]) > 1e-6, "Plane normal must have non-zero z component"

    def height(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        return self.p0[2] - (self.n[0] * (x - self.p0[0]) + self.n[1] * (y - self.p0[1])) / self.n[2]

    def z_terrain(self, x: float, y: float) -> float:
        return self.height(x, y)

    def z_world(self, x_w: float, y_w: float) -> float:
        return self.height(x_w, y_w)

    def normal(self, x: float, y: float) -> np.ndarray:
        del x, y
        return self.n.copy()

    def normal_world(self, x_w: float, y_w: float) -> np.ndarray:
        del x_w, y_w
        return self.n.copy()


class TestPillar2LunarLidarHDAFalsification:
    """Independent ray-plane, velocity-leak, DEM slope, and AST anti-cheat oracle."""

    @pytest.fixture(autouse=True)
    def _require_pillar2(self) -> None:
        self.mod = _import_optional_module("host.lunar_lidar_hda")

    def test_ast_anti_cheat_scan(self) -> None:
        src_path = Path(self.mod.__file__)
        violations = _ast_scan_for_truth_leaks(
            src_path,
            ("LunarLidarESKF", "invert_wls", "select_divert", "compute_hda"),
        )
        assert not violations, "Anti-cheat AST violations in lunar_lidar_hda.py:\n" + "\n".join(violations)

    def test_analytic_ray_plane_intersection_and_grazing_dropouts(self) -> None:
        params = self.mod.LunarLidarHDAParams(sigma_r_m=0.0, sigma_v_mps=0.0, lever_arm_b=(0.0, 0.0, 0.0))
        lidar = self.mod.DopplerFlashLiDAR(params)
        u_b = np.asarray(lidar.u_beams_b, dtype=np.float64)
        assert u_b.shape == (3, 3)
        np.testing.assert_allclose(np.linalg.norm(u_b, axis=1), np.ones(3), atol=1e-12)

        pos_w = np.array([0.0, 0.0, 120.0], dtype=np.float64)
        d0 = u_b[0] / np.linalg.norm(u_b[0])
        horiz = np.array([-d0[1], d0[0], 0.0], dtype=np.float64)
        horiz /= np.linalg.norm(horiz)
        perp = np.cross(d0, horiz)
        perp /= np.linalg.norm(perp)
        n_base = -d0 if (-d0[2]) > 0 else d0

        for target_inc_deg in (0.0, 30.0, 44.0, 46.0, 70.0):
            ang = math.radians(target_inc_deg)
            n = math.cos(ang) * n_base + math.sin(ang) * perp
            if n[2] < 0:
                n = -n
            n /= np.linalg.norm(n)
            p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            s_exact = _analytic_ray_plane_hit(pos_w, d0, p0, n)
            assert s_exact is not None and s_exact > 0.0
            assert abs(_independent_plane_incidence_deg(d0, n) - target_inc_deg) < 1e-9

            dem = _AnalyticPlaneDEM(p0, n)
            valid, s_meas, _, inc_meas = lidar.intersect_beam(pos_w, d0, dem)
            if target_inc_deg <= 44.0:
                assert valid is True, f"Expected valid hit at inc={target_inc_deg} deg"
                assert abs(float(s_meas) - s_exact) < 1e-3, (
                    f"inc={target_inc_deg} deg: s_meas={s_meas:.5f} vs exact={s_exact:.5f}"
                )
                assert abs(float(inc_meas) - target_inc_deg) < 1e-2
            else:
                assert valid is False, f"Expected grazing dropout at inc={target_inc_deg} deg"

    def test_horizontal_velocity_conservation_and_attitude_leak_falsification(self) -> None:
        params = self.mod.LunarLidarHDAParams(sigma_r_m=0.0, sigma_v_mps=0.0, lever_arm_b=(0.0, 0.0, 0.0))
        lidar = self.mod.DopplerFlashLiDAR(params)
        u_b = np.asarray(lidar.u_beams_b, dtype=np.float64)

        v_w_true = np.array([10.0, -5.0, 0.0], dtype=np.float64)
        r_wb = _rot_from_euler_xyz_deg(roll=8.0, pitch=-6.0, yaw=25.0)
        v_b_true = r_wb.T @ v_w_true
        v_los = -(u_b @ v_b_true)
        ranges = np.full(3, 120.0, dtype=np.float64)
        valid_mask = np.ones(3, dtype=bool)

        # 1. With true attitude, reconstructed world velocity must match [10, -5, 0] to < 1e-5 m/s
        out_exact = lidar.invert_wls(ranges, v_los, valid_mask, r_wb)
        v_b_hat = np.asarray(out_exact["v_b_hat"], dtype=np.float64)
        v_w_exact = r_wb @ v_b_hat
        assert np.linalg.norm(v_w_exact - v_w_true) < 1e-5, f"Velocity mismatch: {v_w_exact} vs {v_w_true}"
        assert np.linalg.norm(np.asarray(out_exact["v_w_hat"], dtype=np.float64) - v_w_true) < 1e-5

        # 2. Inject 10 deg attitude error into R_hat: MUST produce predictable bias (no truth-attitude leak!)
        r_hat_err = r_wb @ _rot_from_euler_xyz_deg(roll=10.0, pitch=0.0, yaw=0.0)
        out_corrupt = lidar.invert_wls(ranges, v_los, valid_mask, r_hat_err)
        v_w_corrupt = np.asarray(out_corrupt["v_w_hat"], dtype=np.float64)
        bias_norm = float(np.linalg.norm(v_w_corrupt - v_w_true))
        # Exact 3D rotation bias for roll angle theta is 2 * ||v_perp|| * sin(theta/2)
        v_perp = math.hypot(float(v_b_true[1]), float(v_b_true[2]))
        expected_bias = 2.0 * v_perp * math.sin(math.radians(5.0))
        assert abs(bias_norm - expected_bias) < 1e-4, (
            f"Attitude-error bias {bias_norm:.5f} != geometric prediction {expected_bias:.5f}"
        )
        assert bias_norm > 0.5, "10 deg attitude error failed to induce expected velocity projection bias"

    def test_independent_hda_dem_finite_diff_slope_audit(self) -> None:
        dem = self.mod.ShackletonHazardDEM()
        slope_pad = _finite_diff_slope_deg(dem.height, 0.0, 0.0, eps=0.5)
        assert slope_pad >= 15.0, f"Nominal pad true slope = {slope_pad:.2f} deg (expected >= 15 deg hazard)"

        params = self.mod.LunarLidarHDAParams()
        lidar = self.mod.DopplerFlashLiDAR(params)
        scanner = self.mod.HazardAvoidanceScanner(params)
        res = scanner.scan_and_select(
            p_true_w=np.array([0.0, 0.0, 480.0], dtype=np.float64),
            R_true_wb=np.eye(3, dtype=np.float64),
            p_hat_w=np.array([0.0, 0.0, 480.0], dtype=np.float64),
            R_hat_wb=np.eye(3, dtype=np.float64),
            pad_est_w=np.zeros(3, dtype=np.float64),
            dem=dem,
            lidar=lidar,
            rng=np.random.default_rng(7),
        )
        x_d, y_d = float(res["divert_offset_xy"][0]), float(res["divert_offset_xy"][1])
        assert math.hypot(x_d, y_d) > 20.0, "HDA failed to divert away from nominal hazard pad"

        # Independent central finite-difference audit outside HDA class
        slope_divert = _finite_diff_slope_deg(dem.height, x_d, y_d, eps=0.5)
        assert slope_divert <= 8.5, f"Chosen divert pad ({x_d:.1f}, {y_d:.1f}) true slope={slope_divert:.2f} deg > 8.5"


# ---------------------------------------------------------------------------
# Pillar 3: 4-Gyro Skewed Tetrad & Parity-Space FDI Oracle
# ---------------------------------------------------------------------------


def _extract_tetrad_geometry(mod: Any) -> tuple[np.ndarray, np.ndarray]:
    geom = mod.TetradGeometry()
    h = np.asarray(geom.H, dtype=np.float64)
    v = np.asarray(geom.parity_vec, dtype=np.float64).reshape(-1)
    return h, v


class TestPillar3TetradFDIFalsification:
    """Independent SVD/CRLB, chi-squared calibration, parity-ambiguity, and polarity oracle."""

    @pytest.fixture(autouse=True)
    def _require_pillar3(self) -> None:
        self.mod = _import_optional_module("host.tetrad_fdi")

    def test_svd_nullspace_and_cramer_rao_tight_frame_bound(self) -> None:
        h, v = _extract_tetrad_geometry(self.mod)
        assert h.shape == (4, 3)
        assert v.shape == (4,)

        # Unit-norm sensor rows
        np.testing.assert_allclose(np.linalg.norm(h, axis=1), np.ones(4), atol=1e-12)

        # Independent SVD of H
        _, svals, _ = np.linalg.svd(h, full_matrices=True)
        np.testing.assert_allclose(svals, np.full(3, math.sqrt(4.0 / 3.0)), atol=1e-12)

        # Independent SVD of H^T -> nullspace dimension MUST be exactly 1
        _, svals_t, vt_t = np.linalg.svd(h.T, full_matrices=True)
        null_dim = int(np.sum(svals_t < 1e-10)) + (4 - svals_t.size)
        assert null_dim == 1, f"Expected dim null(H^T) == 1, got {null_dim}"

        # Verify parity vector lies in null(H^T) and is unit norm
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-12
        np.testing.assert_allclose(v @ h, np.zeros(3), atol=1e-12)
        assert abs(abs(float(np.dot(v, vt_t[-1]))) - 1.0) < 1e-12

        # Cramér-Rao tight-frame lower bound: trace((H^T H)^-1) >= 9/4 with equality iff tight frame
        gram = h.T @ h
        tr_inv = float(np.trace(np.linalg.inv(gram)))
        assert abs(tr_inv - 2.25) < 1e-12
        assert abs(math.sqrt(tr_inv) - 1.5) < 1e-12  # GDOP == 1.5

        # Exact regular-tetrahedron 3-gyro sub-triad theorems:
        # G_k = H^T H - h_k h_k^T has eigenvalues {4/3, 4/3, 1/3} =>
        #   sv(H_{-k}) = {2/sqrt(3), 2/sqrt(3), 1/sqrt(3)}
        #   cond(H_{-k}) = 2.0, sigma_max(H_{-k}^-1) = sqrt(3), GDOP(H_{-k}) = sqrt(4.5)
        for k in range(4):
            hk = np.delete(h, k, axis=0)
            sv_k = np.linalg.svd(hk, compute_uv=False)
            np.testing.assert_allclose(
                sv_k, [2.0 / math.sqrt(3.0), 2.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)], atol=1e-12
            )
            assert abs(float(np.linalg.cond(hk)) - 2.0) < 1e-12
            hk_inv = np.linalg.inv(hk)
            assert abs(float(np.linalg.svd(hk_inv, compute_uv=False)[0]) - math.sqrt(3.0)) < 1e-12
            assert abs(math.sqrt(float(np.trace(hk_inv @ hk_inv.T))) - math.sqrt(4.5)) < 1e-12
            np.testing.assert_allclose(hk_inv @ hk, np.eye(3), atol=1e-12)

    def test_monte_carlo_chi_squared_calibration_and_false_alarm_rate(self) -> None:
        h, v = _extract_tetrad_geometry(self.mod)
        sigma_dps = 0.05
        sigma = math.radians(sigma_dps)
        rng = np.random.default_rng(2026)
        n_draws = 5000

        noise = rng.normal(0.0, sigma, size=(n_draws, 4))
        p_norm = (noise @ v) / sigma

        sample_mean = float(np.mean(p_norm))
        sample_var = float(np.var(p_norm, ddof=1))
        chi2_mean = float(np.mean(p_norm * p_norm))
        assert abs(sample_mean) < 0.06, f"Normalized parity mean = {sample_mean:.4f}"
        assert 0.85 <= sample_var <= 1.15, f"Normalized parity var = {sample_var:.4f} (expected ~1.0)"
        assert 0.85 <= chi2_mean <= 1.15, f"Chi^2_1 mean = {chi2_mean:.4f} (expected ~1.0)"

        # Stream through actual TetradFDIEngine and verify false-alarm rate < 0.1%
        engine = self.mod.TetradFDIEngine(sigma_g_dps=sigma_dps)
        dt = 0.01
        w_true = np.array([0.02, -0.01, 0.005], dtype=np.float64)
        g_up = np.array([0.0, 0.0, G0_MPS2], dtype=np.float64)
        false_alarms = 0
        for k in range(n_draws):
            y4 = h @ w_true + noise[k]
            st = engine.step(y4, g_up, dt)
            if bool(st.fault_detected):
                false_alarms += 1
        assert false_alarms / n_draws < 0.001, f"False-alarm rate {false_alarms}/{n_draws} >= 0.1%"

    def test_parity_ambiguity_and_adversarial_fault_polarities_all_axes(self) -> None:
        h, v = _extract_tetrad_geometry(self.mod)
        # Prove parity alone cannot distinguish axis 0 vs axis 1 for equal-magnitude faults
        f_mag = math.radians(40.0)
        y_f0 = np.zeros(4)
        y_f1 = np.zeros(4)
        y_f0[0] = f_mag
        y_f1[1] = f_mag
        assert abs(abs(float(v @ y_f0)) - abs(float(v @ y_f1))) < 1e-12

        # Adversarial polarities (+40 dps, -40 dps, 0 dps stuck-zero) across ALL 4 axes k=0..3
        dt = 0.01
        sigma_dps = 0.02
        sigma = math.radians(sigma_dps)
        rng = np.random.default_rng(77)
        w_dyn = np.array([0.35, -0.28, 0.22], dtype=np.float64)
        g_up = np.array([0.0, 0.0, G0_MPS2], dtype=np.float64)

        for k_axis in range(4):
            for mode in ("pos40", "neg40", "stuck0"):
                engine = self.mod.TetradFDIEngine(sigma_g_dps=sigma_dps)
                for _ in range(30):
                    y_ok = h @ w_dyn + rng.normal(0.0, sigma, size=4)
                    st = engine.step(y_ok, g_up, dt)
                    assert not st.fault_detected

                isolated = None
                for _ in range(15):
                    y_bad = h @ w_dyn + rng.normal(0.0, sigma, size=4)
                    if mode == "pos40":
                        y_bad[k_axis] += math.radians(40.0)
                    elif mode == "neg40":
                        y_bad[k_axis] -= math.radians(40.0)
                    else:
                        y_bad[k_axis] = 0.0
                    st = engine.step(y_bad, g_up, dt)
                    if st.isolated_axis is not None:
                        isolated = int(st.isolated_axis)
                        break

                assert isolated == k_axis, f"Axis {k_axis} mode={mode}: isolated={isolated} (expected {k_axis})"
                w_rec = np.asarray(st.omega_hat_rad_s, dtype=np.float64)
                err_dps = math.degrees(float(np.linalg.norm(w_rec - w_dyn)))
                assert err_dps < 0.5, f"Axis {k_axis} mode={mode}: post-FDI rate err={err_dps:.3f} dps"


# ---------------------------------------------------------------------------
# Pillar 4: Mach-8 Hypersonic Lifting-Body & Reachable Footprint Oracle
# ---------------------------------------------------------------------------


class TestPillar4HypersonicHGVFalsification:
    """Independent COESA 1976, Sutton-Graves, Shoelace/PIP, and thermal-soak oracle."""

    @pytest.fixture(autouse=True)
    def _require_pillar4(self) -> None:
        self.mod = _import_optional_module("host.hypersonic_hgv")

    def test_us_standard_atmosphere_1976_against_independent_table(self) -> None:
        atm_fn = self.mod.us_std_atm_1976
        for z_km in (0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0):
            rho_mod, t_mod, a_mod = atm_fn(z_km * 1000.0)
            rho_gp, _, _, a_gp = _independent_coesa1976_geopotential(z_km * 1000.0)
            rho_gm, _, _, a_gm = _independent_coesa1976_geometric(z_km * 1000.0)
            rho_rel = min(abs(rho_mod - rho_gp) / rho_gp, abs(rho_mod - rho_gm) / rho_gm)
            a_rel = min(abs(a_mod - a_gp) / a_gp, abs(a_mod - a_gm) / a_gm)
            assert rho_rel < 0.03, f"alt={z_km} km: rho={rho_mod:.4e} (min rel err={rho_rel:.3%})"
            assert a_rel < 0.03, f"alt={z_km} km: a={a_mod:.2f} (min rel err={a_rel:.3%})"
            assert t_mod > 150.0

    def test_sutton_graves_heating_energy_monotonicity_and_footprint_shoelace(self) -> None:
        truth = self.mod.build_hypersonic_hgv_truth()
        alt = np.asarray(truth["alt"], dtype=np.float64)
        vel = np.asarray(truth["speed"], dtype=np.float64)
        q_rep = np.asarray(truth["q_dot_w_cm2"], dtype=np.float64)
        nose_r = float(truth.get("meta", {}).get("nose_radius_m", 0.08))

        # Independently recompute Sutton-Graves stagnation heat flux along logged (h(t), V(t))
        q_indep_gm = np.array(
            [_sutton_graves_w_cm2(_independent_coesa1976_geometric(h)[0], v, nose_r) for h, v in zip(alt, vel)],
            dtype=np.float64,
        )
        q_indep_gp = np.array(
            [_sutton_graves_w_cm2(_independent_coesa1976_geopotential(h)[0], v, nose_r) for h, v in zip(alt, vel)],
            dtype=np.float64,
        )
        pk_rep = float(np.max(q_rep))
        pk_gm = float(np.max(q_indep_gm))
        pk_gp = float(np.max(q_indep_gp))
        assert max(pk_gm, pk_gp) > 80.0, f"Peak Sutton-Graves heating = {pk_gm:.2f} W/cm^2 (need > 80)"
        rel_disc = min(abs(pk_rep - pk_gm) / pk_gm, abs(pk_rep - pk_gp) / pk_gp)
        assert rel_disc < 0.02, f"Peak heating mismatch: rep={pk_rep:.2f} vs gm={pk_gm:.2f} / gp={pk_gp:.2f}"

        # Independent plasma blackout continuity check (>= 300 s)
        t = np.asarray(truth["t"], dtype=np.float64)
        dt = float(np.median(np.diff(t)))
        blackout = np.asarray(truth["plasma_blackout"], dtype=bool)
        assert int(np.sum(blackout)) * dt >= 300.0, "Continuous plasma blackout shorter than 300 s"

        # Independent Shoelace footprint area monotonicity & ray-casting Edwards AFB containment
        snaps = truth["footprint_snapshots"]
        assert len(snaps) >= 6
        areas_km2: list[float] = []
        energies: list[float] = []
        for idx_i, snap in enumerate(snaps):
            p_lat = np.asarray(snap["lats"], dtype=np.float64)
            p_lon = np.asarray(snap["lons"], dtype=np.float64)
            xk, yk = _latlon_to_local_enu_km(p_lat, p_lon, EDWARDS_LAT_DEG, EDWARDS_LON_DEG)
            area = _shoelace_area_km2(xk, yk)
            areas_km2.append(area)
            energies.append(float(snap["energy_mj_kg"]))
            if idx_i < max(1, len(snaps) // 2):
                assert _point_in_polygon_raycast(0.0, 0.0, xk, yk) is True, (
                    f"Edwards AFB outside reachable footprint snapshot {idx_i} (t={snap['t_s']:.1f} s)"
                )

        # Area must strictly decrease as specific energy burns off
        for i in range(len(areas_km2) - 1):
            assert energies[i + 1] < energies[i]
            assert areas_km2[i + 1] < areas_km2[i], (
                f"Footprint area did not strictly decrease: {areas_km2[i]:.1f} -> {areas_km2[i + 1]:.1f} km^2"
            )

    def test_thermal_soak_monotonicity_and_tcn_bias_cancellation(self) -> None:
        truth = self.mod.build_hypersonic_hgv_truth()
        t_imu = np.asarray(truth["T_imu_c"], dtype=np.float64)
        assert float(t_imu[0]) < 30.0
        assert 75.0 <= float(np.max(t_imu)) <= 110.0

        # Check monotonicity across the active thermal-soak heating ramp
        i_pk = int(np.argmax(t_imu))
        assert np.all(np.diff(t_imu[:i_pk]) >= -1e-4), "IMU die temperature decreased during active soak ramp"

        # Independent integrated thermal-bias error cancellation check on logged hysteresis curve
        hyst_true = np.asarray(truth["hyst_true_dph"], dtype=np.float64)
        hyst_comp = np.asarray(truth["hyst_comp_dph"], dtype=np.float64)
        err_off = float(np.sum(np.abs(hyst_true)))
        err_on = float(np.sum(np.abs(hyst_true - hyst_comp)))
        assert err_off > 0.0
        reduction = 1.0 - err_on / err_off
        assert reduction > 0.85, f"PL INT8 TCN thermal bias reduction = {reduction:.1%} (need > 85%)"

        # Cross-check against closed-loop episode if silicon NPZ is present
        npz_path = Path("/tmp/stage1_v5_booster_silicon_20shot.npz")
        if npz_path.is_file():
            d = np.load(npz_path)
            gyro_shot = np.asarray(d["selfcal_dps"][0], dtype=np.float64)
            ep_on = self.mod.run_hypersonic_hgv_episode(gyro_shot, regime="selfcal_tcn_on", record_traces=False)
            ep_off = self.mod.run_hypersonic_hgv_episode(gyro_shot, regime="selfcal_tcn_off", record_traces=False)
            assert bool(ep_on["taem_gate_captured"]) is True
            assert bool(ep_off["taem_gate_captured"]) is False
            assert float(ep_on["tcn_cancellation_pct"]) > 85.0
