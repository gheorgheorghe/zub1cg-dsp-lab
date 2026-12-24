"""IMU HOOTL threaded mission loop, scenario truth cache, rewind/seek & guided demos."""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import pickle
import tempfile
import threading
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from host.celestial_star_nav import CelestialStarTracker
from host.generate_hil_imu_csvs import (
    G0,
    R_EARTH,
    TIERS,
    build_automotive_truth,
    build_bqm_missile_truth,
    build_pedestrian_loop_truth,
    build_startracker_truth,
)
from host.gnc_closed_loop import (
    CascadedBendingNotch,
    ClosedLoopGNCPlant,
    StructuralBendingPlant,
    booster_vib_profile_g_rms,
)
from host.gyro_dashboard import (
    HIL_FS_HZ,
    SMALL_COEFF_FRAC,
    default_lpf_shift_for_fs,
)
from host.hootl.hw_driver import (
    REG_TCN_STATUS,
    STAGE1_V4_VERSION,
    VALID_FS_HIL_HZ,
    HardwareDriverMixin,
)
from host.hootl.scenarios import (
    G_MOON,
    MU_EARTH,
    SCENARIO_GEO_ANCHORS,
    SCENARIO_META,
    _build_hypersonic_hgv_cockpit_truth,
    _fit_map_zoom,
    _load_r5f_fc_summary,
    _rotvec_to_mat,
    _xyz_to_latlon,
    build_booster_rtls_truth,
    build_lunar_lander_truth,
    build_monaco_gp_truth,
    build_pikes_peak_truth,
    build_real_adsb_737_truth,
    build_real_iss_leo_truth,
    build_sf_ggb_truth,
    build_stelvio_truth,
    build_submarine_canyon_truth,
    build_t38_maneuvers_truth,
    build_wingsuit_truth,
)
from host.hootl.sensor_models import (
    BASELINE_MODES,
    FILTER_LABELS,
    TIER_LABELS,
    StreamingMockTriad,
    StreamingNavFilter,
    _build_effective_tier_cfg,
    _load_saved_adev_presets,
    _preset_gyro_params,
)
from host.hootl.telemetry import build_chunk_telemetry
from host.imu_client import ImuNavCmd
from host.mars_moi_fleet import (
    build_mars_moi_cockpit_truth,
    mars_gravity_accel,
)
from host.tetrad_fdi import RedundantGyroGeometry, TetradFDIEngine, TetradGeometry
from host.zuboard_client import ZUBoardClient
from model.mems_gyro_model import DEG2RAD, PRESETS, RAD2DEG


class LiveIMUServerState(HardwareDriverMixin):
    """Background acquisition loop driving live XCZU1CG 3-Axis Triad + ESKF."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.host = args.host
        self.port = args.port
        self.mock = bool(args.mock)
        self.turbo_div = int(args.turbo_div)
        self.pl_clk_hz = float(getattr(args, "pl_clk_mhz", 200.0)) * 1_000_000.0
        init_fs_hil = float(getattr(args, "fs_hil_hz", HIL_FS_HZ))
        if init_fs_hil not in VALID_FS_HIL_HZ:
            init_fs_hil = HIL_FS_HZ
        self._fs_hil_hz = init_fs_hil
        self._lpf_shift = default_lpf_shift_for_fs(init_fs_hil)
        self._hw_full_reinit = True
        self.p = PRESETS["drg_11khz_q100k"]
        self.lock = threading.Lock()
        self._hw_bus_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.hw_version = STAGE1_V4_VERSION
        self.n_cores = 3
        self.use_triad = True
        self.has_pl_tcn = False
        self.has_tier2_ftrt = False
        self.client: ZUBoardClient | None = None
        self.mock_triad = StreamingMockTriad()
        self.ghost_triad = StreamingMockTriad()

        if not self.mock:
            self.client = ZUBoardClient(host=self.host, port=self.port, timeout=8.0, mock=False)
            self.hw_version = int(self.client.reg_read(0xEC))
            st_reg = int(self.client.reg_read(0xE4))
            self.n_cores = (st_reg >> 8) & 0xFF
            if self.hw_version != STAGE1_V4_VERSION:
                raise RuntimeError(
                    f"Expected Stage 1 v4 bitstream (0x{STAGE1_V4_VERSION:08X}), "
                    f"but ZUBoard reported 0x{self.hw_version:08X}. Boot with: PROJECT=stage1_mems make boot"
                )
            self.use_triad = self.n_cores == 3
            if not self.use_triad:
                raise RuntimeError(f"Expected 3-Axis Triad (STATUS[15:8]=3), got {self.n_cores}")
            try:
                tcn_st = int(self.client.reg_read(REG_TCN_STATUS))
                self.has_pl_tcn = ((tcn_st >> 8) & 0xFF) == 0xA5
                tcn_nib = (tcn_st >> 4) & 0xF
                self.has_tier2_ftrt = self.has_pl_tcn and (tcn_nib >= 2)
                self.ftrt_tier = tcn_nib if self.has_pl_tcn else 1
                if self.has_tier2_ftrt:
                    if tcn_nib >= 3:
                        if self.turbo_div in (32, 22):
                            self.turbo_div = 14
                        if abs(self.pl_clk_hz - 200_000_000.0) < 1e3 or abs(self.pl_clk_hz - 240_000_000.0) < 1e3:
                            self.pl_clk_hz = 270_000_000.0
                    else:
                        if self.turbo_div == 32:
                            self.turbo_div = 22
                        if abs(self.pl_clk_hz - 200_000_000.0) < 1e3:
                            self.pl_clk_hz = 240_000_000.0
            except Exception:
                self.has_pl_tcn = False
                self.has_tier2_ftrt = False
                self.ftrt_tier = 1

        self.cfg: dict[str, Any] = {
            "scenario": args.scenario,
            "tier": args.tier,
            "gyro_params": _preset_gyro_params(args.tier),
            "baseline_mode": "consumer_openloop",
            "tempco": True,
            "slew_freeze": True,
            "notch_2f0": True,
            "boxcar_log2": 13,
            "tcn_comp": True,
            "fs_hil_hz": init_fs_hil,
            "filter_mode": args.filter_mode,
            "time_warp": SCENARIO_META[args.scenario]["default_warp"],
            "gnss_jammed": False,
            "gnss_hold_off": False,
            "dvl_hold_off": False,
            "trn_hold_off": False,
            "gnc_closed_loop": False,
            "gnc_wind_mps": 0.0,
            "gnc_wind_az_deg": 215.0,
            "gnc_thrust_pct": 0.0,
            "gnc_isp_pct": 0.0,
            "celestial_aiding": False,
            "flex_notch": True,
            "dark_lidar_on": True,
            "mars_eclipse_blackout": True,
            "endurance_mode": False,
            "fdi_arch": "tetrad_4",
            "fdi_fault_mode": "step",
            "kill_gyro_axis": -1,
            "paused": False,
        }
        self.adev_presets = _load_saved_adev_presets()

        # Fault injection timers (in mission seconds)
        self.thermal_shock_rem_s = 0.0
        self.thermal_cycle_active = False
        self.thermal_cycle_t0 = 0.0
        self.thermal_cycle_dur_s = 14.0
        self._last_temp_wall_t = time.perf_counter()
        self.thermal_temp_c = 25.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0
        self.hyst_state_live = 0.0
        self.last_temp_live = 25.0

        self._truth_cache_lock = threading.Lock()
        self._truth_cache: dict[str, dict[str, Any]] = {}
        self.truth: dict[str, Any] = {}
        self.idx = 0
        self.seq = 0
        self.nav: StreamingNavFilter | None = None
        self.nav_lunar_trn: StreamingNavFilter | None = None
        self.nav_lunar_shadow: StreamingNavFilter | None = None
        self.gnc_plant: ClosedLoopGNCPlant | None = None
        self._booster_flex_plant = StructuralBendingPlant(fs_hz=100.0)
        self._booster_flex_notch = CascadedBendingNotch(fs_hz=100.0)
        self._booster_flex_prev_g_filt = 0.0
        self._booster_flex_prev_g_raw = 0.0
        self._tetrad_geom = TetradGeometry()
        self._tetrad_fdi = TetradFDIEngine(geometry=self._tetrad_geom, sigma_g_dps=0.010)
        self._multi_fdi_geoms: dict[str, RedundantGyroGeometry] = {
            "tetrad_4": RedundantGyroGeometry("tetrad_4"),
            "pentad_5": RedundantGyroGeometry("pentad_5"),
            "dual_box_6": RedundantGyroGeometry("dual_box_6"),
        }
        self._fdi_ramp_age_s = 0.0
        self._fdi_multi_cusum = 0.0
        self._fdi_multi_p_accum = np.zeros(3, dtype=np.float64)
        self._fdi_multi_isolated_ax: int | None = None
        self._fdi_multi_ambiguous = False
        self._fdi_rng = np.random.default_rng(9102)
        self._mars_burn_dv_loss_active = 0.0
        self._mars_burn_dv_loss_ghost = 0.0
        self._last_tetrad_status: dict[str, Any] = {
            "arch": "tetrad_4",
            "n_gyros": 4,
            "parity_dim": 1,
            "fault_mode": "step",
            "kill_axis": -1,
            "parity_z": 0.0,
            "cusum_stat": 0.0,
            "mode": "NOMINAL_4GYRO",
            "isolated_axis": None,
            "faulted_axes": [],
            "ambiguous": False,
            "ramp_dps": 0.0,
            "gdop_active": round(float(self._tetrad_geom.gdop_full), 4),
            "fault_detected": False,
            "fault_isolated": False,
            "axes_h": self._multi_fdi_geoms["tetrad_4"].H.round(4).tolist(),
        }
        self._r5f_fc_summary: dict[str, Any] = _load_r5f_fc_summary()
        self.star_tracker = CelestialStarTracker()
        self._last_celestial: dict[str, Any] | None = None
        self._last_rate_rms_dps: float = 0.001
        self.r5f_step_id = 0
        self.r5f_ready = False
        self.r5f_last_mb: dict[str, Any] = {
            "eskf_us": 0,
            "ai_us": 0,
            "wcet_us": 0,
            "p_zupt": 0.0,
            "steps": 0,
            "ai_evals": 0,
        }
        self.ghost_p = np.zeros(3)
        self.ghost_v = np.zeros(3)
        self.ghost_R = np.eye(3)
        self.rng_accel = np.random.default_rng(20261204)
        self.rng_odo = np.random.default_rng(20261205)

        self.hist_track: deque[dict[str, Any]] = deque(maxlen=420)
        self.hist_err: deque[dict[str, Any]] = deque(maxlen=320)
        self.hist_pl: deque[dict[str, Any]] = deque(maxlen=240)
        self.hist_ft: deque[dict[str, Any]] = deque(maxlen=260)
        self.star_att_hist: deque[tuple[float, float]] = deque(maxlen=64)
        self.star_ghost_hist: deque[tuple[float, float]] = deque(maxlen=64)

        self._hw_dirty = True
        self._reset_mission_flag = True
        self._force_one_chunk = True
        self._need_r5f_reset = False
        self._pending_rewind_s: float | None = None
        self._pending_seek_s: float | None = None
        self._mission_end_wall_t: float | None = None
        self._rewind_snaps: deque[dict[str, Any]] = deque(maxlen=200)
        self.reset_gen = 0
        self.latest_payload: dict[str, Any] = {}
        self._last_df_hw = 0.0
        self._ctrl_triad_stream = 0
        self._osr = 1
        self._fs_hw = 100.0
        self._cor_scale = 0.5 * (2.0 * self.p.angular_gain * DEG2RAD) / self._fs_hil_hz * float(1 << SMALL_COEFF_FRAC)
        self.pl_reg_readback: dict[str, Any] | None = None

        # Guided Fault Demos (Thermal+GNSS and Vibration+SlewFreeze CTRL[11])
        self._demo_active = False
        self._demo_mode = "thermal_gnss"
        self._demo_start_mono = 0.0
        self._demo_stage = -1
        self._demo_stage_durs: tuple[float, float, float, float] = (4.0, 7.0, 7.0, 6.0)
        self._demo_prev_cfg: dict[str, Any] = {}
        self._demo_metrics: dict[str, float] = {}
        self._demo_bands: dict[str, dict[str, Any]] = {}
        self._demo_summary: str | None = None

        # Live FTRT Hardware Autotuner & Closed-Loop 6-DOF What-If Fan state
        self._ftrt_lock = threading.Lock()
        self._ftrt_job_active = False
        self._ftrt_job_seq = 0
        self._autotuned_r5f_params: dict[str, float] | None = None
        self._autotuned_cvg_params: dict[str, float] | None = None
        self._ftrt_last_autotune: dict[str, Any] | None = None
        self._ftrt_last_whatif: dict[str, Any] | None = None
        self._ftrt_envelope_ep2: dict[str, Any] | None = None
        self._ftrt_envelope_ep3: dict[str, Any] | None = None
        self._ftrt_active_view = "whatif"
        self._ftrt_status_meta: dict[str, Any] = {
            "status": "idle",
            "job": None,
            "message": "Ready · 125 kHz PL Triad (270 MHz, II=14) + 500 MHz Cortex-R5F 6-DOF Plant",
            "progress_pct": 0.0,
            "elapsed_s": 0.0,
            "error": None,
        }
        self._preload_saved_ftrt_receipts()

        self._load_scenario(self.cfg["scenario"])
        self._reset_mission_locked()
        self.worker = threading.Thread(target=self._run_loop, name="imu-live-worker", daemon=True)
        self.worker.start()

    def _load_scenario(self, key: str, endurance: bool | None = None) -> dict[str, Any]:
        ext = bool(self.cfg.get("endurance_mode", False)) if endurance is None else bool(endurance)
        cache_key = f"{key}:{'ext' if ext else 'std'}"
        with self._truth_cache_lock:
            cached = self._truth_cache.get(cache_key)
        if cached is not None:
            return cached

        # Fast versioned disk cache across restarts (makes switching to Mars/HGV/Endurance < 40 ms!)
        cache_dir = Path(tempfile.gettempdir()) / "zub1cg_hootl_truth_cache_v3"
        cache_file = cache_dir / f"{key}_{'ext' if ext else 'std'}.pkl"
        if cache_file.is_file():
            try:
                tr_disk = pickle.loads(cache_file.read_bytes())
                if isinstance(tr_disk, dict) and "t" in tr_disk and "plan_x" in tr_disk:
                    with self._truth_cache_lock:
                        self._truth_cache[cache_key] = tr_disk
                    return tr_disk
            except Exception:
                pass

        if key == "auto":
            tr = build_automotive_truth(duration_s=2400.0 if ext else 900.0, fs_hz=20.0)
        elif key == "pikes_peak":
            tr = build_pikes_peak_truth(duration_s=2400.0 if ext else 1080.0, fs_hz=20.0)
        elif key == "stelvio":
            tr = build_stelvio_truth(duration_s=2400.0 if ext else 900.0, fs_hz=20.0)
        elif key == "monaco_gp":
            tr = build_monaco_gp_truth(laps=10 if ext else 3, lap_s=80.0, fs_hz=20.0)
        elif key == "sf_ggb":
            tr = build_sf_ggb_truth(duration_s=1800.0 if ext else 660.0, fs_hz=20.0)
        elif key == "submarine":
            tr = build_submarine_canyon_truth(duration_s=10800.0 if ext else 5400.0, fs_hz=2.0 if ext else 5.0)
        elif key == "wingsuit":
            tr = build_wingsuit_truth(duration_s=300.0 if ext else 120.0, fs_hz=20.0)
        elif key == "booster_rtls":
            tr = build_booster_rtls_truth(duration_s=300.0, fs_hz=10.0)
        elif key == "lunar_lander":
            tr = build_lunar_lander_truth(duration_s=240.0, fs_hz=10.0)
        elif key == "hypersonic_hgv":
            tr = _build_hypersonic_hgv_cockpit_truth(duration_s=750.0, fs_hz=4.0)
        elif key == "mars_moi_fleet":
            tr = build_mars_moi_cockpit_truth(duration_s=3600.0 if ext else 1200.0, fs_hz=1.0 if ext else 2.0)
        elif key == "bqm":
            tr = build_bqm_missile_truth(duration_s=1440.0 if ext else 570.0, fs_hz=20.0, site="vandenberg")
        elif key == "t38":
            tr = build_t38_maneuvers_truth(duration_s=840.0 if ext else 280.0, fs_hz=20.0)
        elif key == "flight737":
            tr = build_real_adsb_737_truth(fs_hz=5.0)
        elif key == "satellite":
            tr = build_real_iss_leo_truth(duration_s=5560.0 if ext else 480.0, fs_hz=2.0 if ext else 10.0)
        elif key == "walk":
            tr = build_pedestrian_loop_truth(duration_s=180.0 if ext else 50.0, fs_hz=100.0)
        elif key == "startracker":
            # Generate continuous SO(3) trajectory directly (60 s soak in endurance mode, 20 s standard)
            raw = build_startracker_truth(mode="vib", duration_s=60.0 if ext else 20.0, fs_hz=100.0)
            f_b = raw["f_b"]
            f_g = raw["f_g_shock"] if "f_g_shock" in raw else (np.linalg.norm(f_b, axis=1) / G0)
            tr = {
                "name": "startracker",
                "fs_hz": 100.0,
                "t": raw["t"],
                "pos_w": np.zeros((len(f_b), 3), dtype=np.float64),
                "vel_w": np.zeros((len(f_b), 3), dtype=np.float64),
                "R_wb": raw["R_wb"],
                "w_b": raw["w_b"],
                "f_b": f_b,
                "f_g_shock": f_g,
                "stop_mask": np.ones(len(f_b), dtype=int),
            }
        else:
            raise ValueError(f"Unknown scenario: {key}")

        # Enforce exact trapezoidal midpoint strapdown closure on legacy CSV & RK4 truth builders
        # so zero-noise unaided strapdown recovers exact pos_w & R_wb to < 0.05 m across every scenario.
        if key in ("auto", "bqm", "walk", "startracker", "mars_moi_fleet") and len(tr["t"]) > 2:
            t_c = np.asarray(tr["t"], dtype=np.float64)
            dt_c = float(t_c[1] - t_c[0])
            vel_c = np.asarray(tr["vel_w"], dtype=np.float64)
            pos_raw_c = np.asarray(tr["pos_w"], dtype=np.float64)
            R_c = np.asarray(tr["R_wb"], dtype=np.float64)
            n_c = len(t_c)
            pos_c = np.zeros_like(pos_raw_c)
            pos_c[0] = pos_raw_c[0]
            for ii in range(n_c - 1):
                pos_c[ii + 1] = pos_c[ii] + 0.5 * (vel_c[ii] + vel_c[ii + 1]) * dt_c
            w_c = np.zeros((n_c, 3), dtype=np.float64)
            for ii in range(n_c - 1):
                w_c[ii] = Rotation.from_matrix(R_c[ii].T @ R_c[ii + 1]).as_rotvec() / dt_c
            w_c[-1] = w_c[-2]
            a_c = np.zeros((n_c, 3), dtype=np.float64)
            a_c[:-1] = (vel_c[1:] - vel_c[:-1]) / dt_c
            a_c[-1] = a_c[-2]
            f_c = np.zeros((n_c, 3), dtype=np.float64)
            center_c = np.array([0.0, 0.0, -R_EARTH], dtype=np.float64)
            g_flat_c = np.array([0.0, 0.0, G0], dtype=np.float64)
            for ii in range(n_c - 1):
                p_mid_c = 0.5 * (pos_c[ii] + pos_c[ii + 1])
                if key == "bqm":
                    rv_c = p_mid_c - center_c
                    g_mid_c = G0 * (rv_c / max(float(np.linalg.norm(rv_c)), 1.0))
                elif key == "mars_moi_fleet":
                    g_mid_c = -mars_gravity_accel(p_mid_c, include_j2=True)
                else:
                    g_mid_c = g_flat_c
                R_mid_c = 0.5 * (R_c[ii] + R_c[ii + 1])
                f_c[ii] = np.linalg.solve(R_mid_c, a_c[ii] + g_mid_c)
            f_c[-1] = f_c[-2]
            tr["pos_w"] = pos_c
            tr["w_b"] = w_c
            tr["f_b"] = f_c
            if key == "bqm":
                tr["alt_msl"] = np.linalg.norm(pos_c - center_c[None, :], axis=1) - R_EARTH

        # Precompute compact planned-path polyline for fast browser rendering
        pos = tr["pos_w"]
        n = len(pos)
        step = max(1, n // 240)
        if key in ("bqm", "t38", "flight737", "satellite"):
            tr["plan_x"] = np.round(pos[::step, 0] / 1000.0, 3).tolist()
            tr["plan_y"] = np.round(pos[::step, 1] / 1000.0, 3).tolist()
            alt_arr = tr["alt_msl"] if "alt_msl" in tr else pos[:, 2]
            if key == "satellite":
                tr["plan_z"] = np.round(alt_arr[::step] / 1000.0, 2).tolist()
                tr["plan_z_unit"] = "km MSL"
            else:
                tr["plan_z"] = np.round(alt_arr[::step], 1).tolist()
                tr["plan_z_unit"] = "m MSL"
            tr["plan_unit"] = "km"
            if "coast_xyz" in tr:
                cx = tr["coast_xyz"]
                tr["coast_x"] = np.round(cx[:, 0] / 1000.0, 2).tolist()
                tr["coast_y"] = np.round(cx[:, 1] / 1000.0, 2).tolist()
        elif key in ("auto", "pikes_peak", "stelvio", "sf_ggb", "submarine", "wingsuit"):
            tr["plan_x"] = np.round(pos[::step, 0] / 1000.0, 3).tolist()
            tr["plan_y"] = np.round(pos[::step, 1] / 1000.0, 3).tolist()
            tr["plan_z"] = np.round(pos[::step, 2], 1).tolist()
            tr["plan_z_unit"] = "m MSL"
            tr["plan_unit"] = "km"
        elif key in ("booster_rtls", "lunar_lander", "hypersonic_hgv", "mars_moi_fleet"):
            tr["plan_x"] = np.round(pos[::step, 0] / 1000.0, 3).tolist()
            tr["plan_y"] = np.round(pos[::step, 1] / 1000.0, 3).tolist()
            tr["plan_z"] = np.round(pos[::step, 2] / 1000.0, 2).tolist()
            tr["plan_z_unit"] = "km MCI" if key == "mars_moi_fleet" else ("km" if key == "lunar_lander" else "km MSL")
            tr["plan_unit"] = "km"
        elif key == "monaco_gp":
            tr["plan_x"] = np.round(pos[::step, 0], 1).tolist()
            tr["plan_y"] = np.round(pos[::step, 1], 1).tolist()
            tr["plan_z"] = np.round(pos[::step, 2], 1).tolist()
            tr["plan_z_unit"] = "m MSL"
            tr["plan_unit"] = "m"
        else:
            tr["plan_x"] = np.round(pos[::step, 0], 2).tolist()
            tr["plan_y"] = np.round(pos[::step, 1], 2).tolist()
            tr["plan_z"] = np.round(pos[::step, 2], 2).tolist()
            tr["plan_z_unit"] = "m"
            tr["plan_unit"] = "m"

        if key in ("hypersonic_hgv", "satellite") and "lat" in tr and "lon" in tr:
            p_lat = tr["lat"][::step]
            p_lon = tr["lon"][::step]
            c_lat, c_lon, m_zoom = _fit_map_zoom(p_lat, p_lon)
            tr["geo_anchor"] = SCENARIO_GEO_ANCHORS[key]
            tr["plan_lat"] = np.round(p_lat, 6).tolist()
            tr["plan_lon"] = np.round(p_lon, 6).tolist()
            tr["center_lat"] = c_lat
            tr["center_lon"] = c_lon
            tr["map_zoom"] = m_zoom
        elif key in SCENARIO_GEO_ANCHORS:
            lat0, lon0, sph = SCENARIO_GEO_ANCHORS[key]
            p_lat, p_lon = _xyz_to_latlon(pos[::step], lat0, lon0, spherical=sph)
            c_lat, c_lon, m_zoom = _fit_map_zoom(p_lat, p_lon)
            tr["geo_anchor"] = (lat0, lon0, sph)
            tr["plan_lat"] = np.round(p_lat, 6).tolist()
            tr["plan_lon"] = np.round(p_lon, 6).tolist()
            tr["center_lat"] = c_lat
            tr["center_lon"] = c_lon
            tr["map_zoom"] = m_zoom
        else:
            tr["geo_anchor"] = None

        with self._truth_cache_lock:
            self._truth_cache[cache_key] = tr
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = cache_file.with_suffix(".pkl.tmp")
            tmp_file.write_bytes(pickle.dumps(tr, protocol=pickle.HIGHEST_PROTOCOL))
            tmp_file.replace(cache_file)
        except Exception:
            pass
        return tr

    def _snapshot_cfg_locked(self) -> dict[str, Any]:
        c = dict(self.cfg)
        c["gyro_params"] = dict(self.cfg["gyro_params"])
        return c

    def _reset_fdi_state_locked(self, clear_kill: bool = True) -> None:
        """Reset multi-gyro parity FDI state while preserving the active constellation schema."""
        self._tetrad_fdi.reset()
        self._fdi_ramp_age_s = 0.0
        self._fdi_multi_cusum = 0.0
        self._fdi_multi_p_accum[:] = 0.0
        self._fdi_multi_isolated_ax = None
        self._fdi_multi_ambiguous = False
        if clear_kill:
            self.cfg["kill_gyro_axis"] = -1
            self.cfg["fdi_fault_mode"] = "step"
        arch_c = str(self.cfg.get("fdi_arch", "tetrad_4"))
        gm_c = self._multi_fdi_geoms.get(arch_c, self._multi_fdi_geoms["tetrad_4"])
        self._last_tetrad_status = {
            "arch": arch_c,
            "n_gyros": gm_c.n_gyros,
            "parity_dim": gm_c.parity_dim,
            "fault_mode": str(self.cfg.get("fdi_fault_mode", "step")),
            "kill_axis": int(self.cfg.get("kill_gyro_axis", -1)),
            "parity_z": 0.0,
            "cusum_stat": 0.0,
            "mode": f"NOMINAL_{gm_c.n_gyros}GYRO",
            "isolated_axis": None,
            "faulted_axes": [],
            "ambiguous": False,
            "ramp_dps": 0.0,
            "gdop_active": round(float(gm_c.gdop_nom), 4),
            "fault_detected": False,
            "fault_isolated": False,
            "axes_h": gm_c.H.round(4).tolist(),
        }

    def _reset_mission_locked(self, preloaded_tr: dict[str, Any] | None = None) -> None:
        sc = self.cfg["scenario"]
        self.truth = preloaded_tr if preloaded_tr is not None else self._load_scenario(sc)
        self.idx = 0
        self._mission_end_wall_t = None
        self._mars_burn_dv_loss_active = 0.0
        self._mars_burn_dv_loss_ghost = 0.0
        self.thermal_shock_rem_s = 0.0
        self.thermal_cycle_active = False
        self.thermal_cycle_t0 = 0.0
        self.thermal_cycle_dur_s = 14.0
        self._last_temp_wall_t = time.perf_counter()
        self.thermal_temp_c = 25.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0
        self.cfg["gnss_jammed"] = False
        self.hyst_state_live = 0.0
        self.last_temp_live = 25.0
        self.hist_track.clear()
        self.hist_err.clear()
        self.hist_pl.clear()
        self.hist_ft.clear()
        self.star_att_hist.clear()
        self.star_ghost_hist.clear()
        self._rewind_snaps.clear()
        self._pending_rewind_s = None
        if not self._demo_active:
            self._demo_bands.clear()

        p0 = self.truth["pos_w"][0]
        v0 = self.truth["vel_w"][0]
        R0 = self.truth["R_wb"][0]
        w0_dps = self.truth["w_b"][0] / DEG2RAD
        eff_tier, _ = _build_effective_tier_cfg(self.cfg["tier"], self.cfg["gyro_params"])
        ghost_tier = eff_tier if self.cfg.get("baseline_mode") == "active_openloop" else TIERS["consumer_mems"]
        self.nav = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
        if sc == "lunar_lander":
            self.nav_lunar_trn = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
            self.nav_lunar_shadow = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
        else:
            self.nav_lunar_trn = None
            self.nav_lunar_shadow = None
        if sc in ("lunar_lander", "booster_rtls") and self.cfg.get("gnc_closed_loop", False):
            self.gnc_plant = ClosedLoopGNCPlant(sc, self.truth, k0=0)
        else:
            self.gnc_plant = None
        self.star_tracker.reset()
        self._booster_flex_plant.reset()
        self._booster_flex_notch.reset()
        self._booster_flex_prev_g_filt = 0.0
        self._booster_flex_prev_g_raw = 0.0
        self._mars_burn_dv_loss_active = 0.0
        self._mars_burn_dv_loss_ghost = 0.0
        self._reset_fdi_state_locked(clear_kill=True)
        self._last_celestial = None
        self._last_rate_rms_dps = 0.001
        # Defer any R5F IPC mailbox I/O outside self.lock so HTTP /api/state & /api/config never stall.
        self._need_r5f_reset = (self.cfg["filter_mode"] == "r5f_eskf_ai")
        self.ghost_p = p0.copy()
        self.ghost_v = v0.copy()
        self.ghost_R = R0.copy()
        self.mock_triad.reset(eff_tier, w0_dps)
        self.ghost_triad.reset(ghost_tier, w0_dps)
        self._reset_mission_flag = False
        self._hw_dirty = True
        self._force_one_chunk = True
        self.reset_gen += 1

    def _record_rewind_snapshot(self, t_cur: float) -> None:
        """Save a lightweight checkpoint for instant multi-step mission Rewind."""
        if self.nav is None:
            return
        dur = float(self.truth["t"][-1]) if "t" in self.truth and len(self.truth["t"]) else 60.0
        min_gap_s = 0.5 if dur <= 120.0 else (1.5 if dur <= 600.0 else 4.0)
        if self._rewind_snaps and (t_cur - self._rewind_snaps[-1]["t_s"]) < min_gap_s:
            return
        self._rewind_snaps.append({
            "idx": int(self.idx),
            "t_s": float(t_cur),
            "nav_p": self.nav.p.copy(),
            "nav_v": self.nav.v.copy(),
            "nav_R": self.nav.R.copy(),
            "nav_ba": self.nav.ba.copy(),
            "nav_bg": self.nav.bg.copy(),
            "nav_P": self.nav.P.copy(),
            "nav_steps": int(self.nav.step_count),
            "nav_ai": self.nav.ai_adapter.snapshot_state(),
            "ghost_p": self.ghost_p.copy(),
            "ghost_v": self.ghost_v.copy(),
            "ghost_R": self.ghost_R.copy(),
            "thermal_temp_c": float(self.thermal_temp_c),
            "thermal_shock_rem_s": float(self.thermal_shock_rem_s),
            "vib_burst_rem_s": float(self.vib_burst_rem_s),
            "gnss_jam_rem_s": float(self.gnss_jam_rem_s),
            "hyst_state_live": float(self.hyst_state_live),
            "last_temp_live": float(self.last_temp_live),
            "lunar_trn": (
                {
                    "p": self.nav_lunar_trn.p.copy(),
                    "v": self.nav_lunar_trn.v.copy(),
                    "R": self.nav_lunar_trn.R.copy(),
                    "ba": self.nav_lunar_trn.ba.copy(),
                    "bg": self.nav_lunar_trn.bg.copy(),
                    "P": self.nav_lunar_trn.P.copy(),
                    "steps": int(self.nav_lunar_trn.step_count),
                }
                if self.nav_lunar_trn is not None
                else None
            ),
            "lunar_shadow": (
                {
                    "p": self.nav_lunar_shadow.p.copy(),
                    "v": self.nav_lunar_shadow.v.copy(),
                    "R": self.nav_lunar_shadow.R.copy(),
                    "ba": self.nav_lunar_shadow.ba.copy(),
                    "bg": self.nav_lunar_shadow.bg.copy(),
                    "P": self.nav_lunar_shadow.P.copy(),
                    "steps": int(self.nav_lunar_shadow.step_count),
                }
                if self.nav_lunar_shadow is not None
                else None
            ),
            "gnc_snap": self.gnc_plant.snapshot() if self.gnc_plant is not None else None,
        })

    def _apply_rewind_locked(self, rewind_s: float) -> None:
        """Step mission playback backward cleanly by ``rewind_s`` mission seconds."""
        self._pending_rewind_s = None
        self._mission_end_wall_t = None
        if not self.truth or "t" not in self.truth or len(self.truth["t"]) == 0:
            self._reset_mission_locked()
            return
        t_arr = self.truth["t"]
        cur_t = float(t_arr[min(max(self.idx - 1, 0), len(t_arr) - 1)])
        target_t = max(0.0, cur_t - max(float(rewind_s), 1.0))

        # Drop checkpoints newer than target_t (and ensure we step back at least 1 checkpoint if available)
        while len(self._rewind_snaps) > 1 and self._rewind_snaps[-1]["t_s"] > target_t:
            self._rewind_snaps.pop()
        if self._rewind_snaps and self._rewind_snaps[-1]["t_s"] >= cur_t - 0.15:
            self._rewind_snaps.pop()

        if not self._rewind_snaps or target_t <= 0.5 or self.nav is None:
            paused_before = bool(self.cfg["paused"])
            self._reset_mission_locked()
            self.cfg["paused"] = paused_before
            return

        snap = self._rewind_snaps[-1]
        self.idx = int(snap["idx"])
        self.nav.p = snap["nav_p"].copy()
        self.nav.v = snap["nav_v"].copy()
        self.nav.R = snap["nav_R"].copy()
        self.nav.ba = snap["nav_ba"].copy()
        self.nav.bg = snap["nav_bg"].copy()
        self.nav.P = snap["nav_P"].copy()
        self.nav.step_count = int(snap["nav_steps"])
        if snap.get("nav_ai") is not None:
            self.nav.ai_adapter.restore_state(snap["nav_ai"])
        self.ghost_p = snap["ghost_p"].copy()
        self.ghost_v = snap["ghost_v"].copy()
        self.ghost_R = snap["ghost_R"].copy()
        self.thermal_temp_c = float(snap["thermal_temp_c"])
        self.thermal_shock_rem_s = float(snap["thermal_shock_rem_s"])
        self.vib_burst_rem_s = float(snap["vib_burst_rem_s"])
        self.gnss_jam_rem_s = float(snap["gnss_jam_rem_s"])
        self.hyst_state_live = float(snap["hyst_state_live"])
        self.last_temp_live = float(snap["last_temp_live"])
        for attr_name, snap_key in (("nav_lunar_trn", "lunar_trn"), ("nav_lunar_shadow", "lunar_shadow")):
            flt = getattr(self, attr_name, None)
            s_flt = snap.get(snap_key)
            if flt is not None and s_flt is not None:
                flt.p = s_flt["p"].copy()
                flt.v = s_flt["v"].copy()
                flt.R = s_flt["R"].copy()
                flt.ba = s_flt["ba"].copy()
                flt.bg = s_flt["bg"].copy()
                flt.P = s_flt["P"].copy()
                flt.step_count = int(s_flt["steps"])
        if self.gnc_plant is not None and snap.get("gnc_snap") is not None:
            self.gnc_plant.restore(snap["gnc_snap"])

        t_cut = float(snap["t_s"]) + 1e-6
        while self.hist_track and self.hist_track[-1]["t"] > t_cut:
            self.hist_track.pop()
        while self.hist_err and self.hist_err[-1]["t"] > t_cut:
            self.hist_err.pop()
        while self.hist_pl and self.hist_pl[-1]["t"] > t_cut:
            self.hist_pl.pop()
        while self.hist_ft and self.hist_ft[-1]["t"] > t_cut:
            self.hist_ft.pop()

        self._need_r5f_reset = (self.cfg["filter_mode"] == "r5f_eskf_ai")
        self._hw_dirty = True
        self._force_one_chunk = True
        self.reset_gen += 1

    def _apply_seek_locked(self, target_t_s: float) -> None:
        """Jump mission playback directly to ``target_t_s`` (clickable phase badges / seek)."""
        self._pending_seek_s = None
        self._mission_end_wall_t = None
        if not self.truth or "t" not in self.truth or len(self.truth["t"]) == 0:
            self._reset_mission_locked()
            return
        t_arr = self.truth["t"]
        n_total = len(t_arr)
        dur = float(t_arr[-1])
        t_clamped = float(np.clip(target_t_s, 0.0, max(0.0, dur - 1.0)))
        if t_clamped <= 0.5:
            paused_before = bool(self.cfg["paused"])
            self._reset_mission_locked()
            self.cfg["paused"] = paused_before
            return

        # If seeking backward into a stored rewind checkpoint that actually covers target_t_s, restore it cleanly
        cur_t = float(t_arr[min(max(self.idx - 1, 0), n_total - 1)])
        if (
            t_clamped < cur_t
            and self._rewind_snaps
            and float(self._rewind_snaps[0].get("t_s", cur_t)) <= t_clamped + 5.0
        ):
            self._apply_rewind_locked(max(1.0, cur_t - t_clamped))
            return

        sc = self.cfg["scenario"]
        idx_target = int(np.clip(np.searchsorted(t_arr, t_clamped), 0, max(0, n_total - 3)))
        tr = self.truth
        p_t = tr["pos_w"][idx_target].copy()
        v_t = tr["vel_w"][idx_target].copy()
        R_t = tr["R_wb"][idx_target].copy()
        w_t_dps = tr["w_b"][idx_target] / DEG2RAD
        eff_tier, _ = _build_effective_tier_cfg(self.cfg["tier"], self.cfg["gyro_params"])
        ghost_tier = eff_tier if self.cfg.get("baseline_mode") == "active_openloop" else TIERS["consumer_mems"]

        self.idx = idx_target
        self.thermal_shock_rem_s = 0.0
        self.thermal_cycle_active = False
        self.thermal_cycle_t0 = 0.0
        self.thermal_cycle_dur_s = 14.0
        self._last_temp_wall_t = time.perf_counter()
        self.thermal_temp_c = 25.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0
        self.cfg["gnss_jammed"] = False
        self.hyst_state_live = 0.0
        self.last_temp_live = 25.0
        self.hist_track.clear()
        self.hist_err.clear()
        self.hist_pl.clear()
        self.hist_ft.clear()
        self.star_att_hist.clear()
        self.star_ghost_hist.clear()
        self._rewind_snaps.clear()
        if not self._demo_active:
            self._demo_bands.clear()

        # Pre-seed compact completed-path breadcrumbs from 0..idx_target so 2D/3D map looks continuous
        scale = 1000.0 if tr.get("plan_unit") == "km" else 1.0
        geo_anchor = tr.get("geo_anchor")
        center_earth = np.array([0.0, 0.0, -R_EARTH])
        n_seed = min(64, max(2, idx_target + 1))
        seed_idxs = np.unique(np.linspace(0, idx_target, n_seed, dtype=int))
        for ks in seed_idxs:
            pk = tr["pos_w"][ks]
            tk = float(tr["t"][ks])
            if geo_anchor is not None:
                la_a, lo_a = _xyz_to_latlon(pk, geo_anchor[0], geo_anchor[1], spherical=geo_anchor[2])
                t_la, t_lo = round(float(la_a[0]), 6), round(float(lo_a[0]), 6)
            else:
                t_la = t_lo = None
            if sc in ("bqm", "t38", "flight737", "satellite"):
                zk = float(tr["alt_msl"][ks]) if "alt_msl" in tr else float(np.linalg.norm(pk - center_earth) - R_EARTH)
                if sc == "satellite":
                    zk /= 1000.0
            elif sc in ("booster_rtls", "lunar_lander"):
                zk = float(pk[2]) / 1000.0
            else:
                zk = float(pk[2])
            self.hist_track.append({
                "t": round(tk, 2),
                "tx": round(float(pk[0]) / scale, 4),
                "ty": round(float(pk[1]) / scale, 4),
                "tz": round(zk, 2),
                "ex": round(float(pk[0]) / scale, 4),
                "ey": round(float(pk[1]) / scale, 4),
                "ez": round(zk, 2),
                "gx": round(float(pk[0]) / scale, 4),
                "gy": round(float(pk[1]) / scale, 4),
                "gz": round(zk, 2),
                "tx_m": round(float(pk[0]), 2),
                "ty_m": round(float(pk[1]), 2),
                "tz_m": round(float(pk[2]), 2),
                "ex_m": round(float(pk[0]), 2),
                "ey_m": round(float(pk[1]), 2),
                "ez_m": round(float(pk[2]), 2),
                "gx_m": round(float(pk[0]), 2),
                "gy_m": round(float(pk[1]), 2),
                "gz_m": round(float(pk[2]), 2),
                "gnss_x_m": None,
                "gnss_y_m": None,
                "gnss_z_m": None,
                "baro_z_m": None,
                "t_lat": t_la,
                "t_lon": t_lo,
                "e_lat": t_la,
                "e_lon": t_lo,
                "g_lat": t_la,
                "g_lon": t_lo,
                "gnss_lat": None,
                "gnss_lon": None,
            })

        self.nav = StreamingNavFilter(sc, p_t, v_t, R_t, self.cfg["tier"])
        if sc == "lunar_lander":
            p0 = tr["pos_w"][0]
            v0 = tr["vel_w"][0]
            R0 = tr["R_wb"][0]
            self.nav = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
            self.nav_lunar_trn = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
            self.nav_lunar_shadow = StreamingNavFilter(sc, p0, v0, R0, self.cfg["tier"])
            for _flt in (self.nav, self.nav_lunar_trn, self.nav_lunar_shadow):
                _flt.ai_adapter.head_stride = 10
            self.ghost_p = p0.copy()
            self.ghost_v = v0.copy()
            self.ghost_R = R0.copy()
            # Exact 10 Hz lunar descent pre-propagation across 0..idx_target
            # so seeking straight to Touchdown displays real accumulated 1/6 g landing ellipses.
            dt_sk = 1.0 / float(tr["fs_hz"])
            rng_sk = np.random.default_rng(1969 + idx_target)
            bias_rad_s = np.array(eff_tier["bias_dph"], dtype=np.float64) * DEG2RAD / 3600.0
            arw_rad_s = float(eff_tier["arw_dps_sqrt_hz"]) * DEG2RAD / math.sqrt(dt_sk)
            acc_bias = np.array(eff_tier["accel_bias_mps2"], dtype=np.float64)
            acc_sig = float(eff_tier["accel_noise_mps2"])
            g_bias_rad = np.array(ghost_tier["bias_dph"], dtype=np.float64) * DEG2RAD / 3600.0
            g_acc_bias = np.array(ghost_tier["accel_bias_mps2"], dtype=np.float64)
            eff_mode_sk = "eskf_ai" if self.cfg["filter_mode"] == "r5f_eskf_ai" else self.cfg["filter_mode"]
            trn_sh_sk = bool(self.cfg.get("trn_hold_off", False))
            g_moon_vec = np.array([0.0, 0.0, G_MOON], dtype=np.float64)
            for ks in range(idx_target):
                w_m = tr["w_b"][ks] + bias_rad_s + rng_sk.normal(0.0, arw_rad_s, 3)
                f_m = tr["f_b"][ks] + acc_bias + rng_sk.normal(0.0, acc_sig, 3)
                in_rng = bool(tr["dvl_valid"][ks])
                v_trn_s = float(tr["v_b_true"][ks, 0] * 1.0015 + rng_sk.normal(0.0, 0.08)) if in_rng else None
                alt_s = float(tr["alt_msl"][ks] + rng_sk.normal(0.0, 1.2))
                self.nav.step(
                    dt=dt_sk, w_meas_rads=w_m, f_meas_mps2=f_m, filter_mode=eff_mode_sk,
                    tier_cfg=eff_tier, gnss_pos=None,
                    v_odo_mps=None if trn_sh_sk else v_trn_s,
                    alt_baro_m=None if trn_sh_sk else alt_s,
                    zupt_hint=bool(tr["stop_mask"][ks]), p_true=tr["pos_w"][ks],
                )
                self.nav_lunar_trn.step(
                    dt=dt_sk, w_meas_rads=w_m, f_meas_mps2=f_m, filter_mode="eskf_ai",
                    tier_cfg=eff_tier, gnss_pos=None, v_odo_mps=v_trn_s, alt_baro_m=alt_s,
                    zupt_hint=bool(tr["stop_mask"][ks]), p_true=tr["pos_w"][ks],
                )
                self.nav_lunar_shadow.step(
                    dt=dt_sk, w_meas_rads=w_m, f_meas_mps2=f_m, filter_mode="eskf_ai",
                    tier_cfg=eff_tier, gnss_pos=None, v_odo_mps=None, alt_baro_m=None,
                    zupt_hint=False, p_true=tr["pos_w"][ks],
                )
                dR_g = _rotvec_to_mat((tr["w_b"][ks] + g_bias_rad) * dt_sk)
                Rg_n = self.ghost_R @ dR_g
                f_g = tr["f_b"][ks] + g_acc_bias
                a_g = 0.5 * (self.ghost_R @ f_g + Rg_n @ f_g) - g_moon_vec
                vg_n = self.ghost_v + a_g * dt_sk
                self.ghost_p = self.ghost_p + 0.5 * (self.ghost_v + vg_n) * dt_sk
                self.ghost_v = vg_n
                self.ghost_R = Rg_n
            for _flt in (self.nav, self.nav_lunar_trn, self.nav_lunar_shadow):
                _flt.ai_adapter.head_stride = 1
        else:
            self.nav_lunar_trn = None
            self.nav_lunar_shadow = None
            self.ghost_p = p_t.copy()
            self.ghost_v = v_t.copy()
            self.ghost_R = R_t.copy()
        self._need_r5f_reset = (self.cfg["filter_mode"] == "r5f_eskf_ai")
        if sc in ("lunar_lander", "booster_rtls") and self.cfg.get("gnc_closed_loop", False):
            self.gnc_plant = ClosedLoopGNCPlant(sc, tr, k0=idx_target)
        else:
            self.gnc_plant = None
        self.star_tracker.reset()
        self._booster_flex_plant.reset()
        self._booster_flex_notch.reset()
        self._booster_flex_prev_g_filt = 0.0
        self._booster_flex_prev_g_raw = 0.0
        self._mars_burn_dv_loss_active = 0.0
        self._mars_burn_dv_loss_ghost = 0.0
        self._reset_fdi_state_locked(clear_kill=True)
        self._last_celestial = None
        self.mock_triad.reset(eff_tier, w_t_dps)
        self.ghost_triad.reset(ghost_tier, w_t_dps)
        self._hw_dirty = True
        self._force_one_chunk = True
        self.reset_gen += 1

    _GUIDED_DEMO_PRESETS: dict[str, tuple[tuple[str, str], ...]] = {
        "thermal_gnss": (
            (
                "1/4 · Clean Baseline Lock",
                "Resetting mission with PL 0xB4 Tempco + TCN ON and nominal GNSS lock.",
            ),
            (
                "2/4 · +30 °C Shock + GNSS Jam (Comp ON)",
                "Heating die toward ~55 °C during GNSS blackout while PL 0xB4 & TCN stay ON.",
            ),
            (
                "3/4 · Uncomp Contrast (0xB4 + TCN OFF)",
                "Live-disabling PL 0xB4 (0x000000) & TCN under active shock + GNSS blackout.",
            ),
            (
                "4/4 · Recovery & Re-Lock",
                "Restoring PL 0xB4 + TCN and clearing GNSS jam to re-acquire tight lock.",
            ),
        ),
        "vib_slew": (
            (
                "1/4 · Calm Baseline (CTRL[11] ON)",
                "Resetting mission with PL CTRL[11] SlewFreeze ON (Schmitt + wideband omega_ff).",
            ),
            (
                "2/4 · Shock / Vib Burst (CTRL[11] ON)",
                "Injecting 180 dps angular shocks + 4.5 m/s² chassis vib while CTRL[11] SlewFreeze protects CLQ.",
            ),
            (
                "3/4 · Unprotected Contrast (CTRL[11] OFF)",
                "Live-disabling PL CTRL[11] (bit [11]=0 · Raw FTR) under active shock to expose phase lag & CLQ blow-up.",
            ),
            (
                "4/4 · Recovery (CTRL[11] Restored)",
                "Re-enabling PL CTRL[11] SlewFreeze and ending shock burst so the loop re-stabilizes.",
            ),
        ),
    }

    def _start_guided_demo_locked(self, scale: float = 1.0, mode: str = "thermal_gnss") -> None:
        s = float(np.clip(scale, 0.02, 1.0))
        eff_mode = mode if mode in self._GUIDED_DEMO_PRESETS else "thermal_gnss"
        self._demo_mode = eff_mode
        self._demo_prev_cfg = {
            "tempco": bool(self.cfg["tempco"]),
            "tcn_comp": bool(self.cfg["tcn_comp"]),
            "slew_freeze": bool(self.cfg["slew_freeze"]),
            "notch_2f0": bool(self.cfg["notch_2f0"]),
        }
        if eff_mode == "vib_slew":
            self._demo_stage_durs = (3.5 * s, 6.0 * s, 6.0 * s, 4.5 * s)
        else:
            self._demo_stage_durs = (4.0 * s, 7.0 * s, 7.0 * s, 6.0 * s)
        self._demo_active = True
        self._demo_start_mono = time.monotonic()
        self._demo_stage = 0
        self._demo_metrics = {
            "base_err_m": 0.0,
            "comp_on_peak_err_m": 0.0,
            "comp_off_peak_err_m": 0.0,
            "comp_on_peak_rate_rms": 0.0,
            "comp_off_peak_rate_rms": 0.0,
            "ghost_peak_err_m": 0.0,
            "peak_temp_c": 25.0,
            "recov_err_m": 0.0,
        }
        self._demo_bands = {}
        self._demo_summary = None
        self.cfg["paused"] = False
        self.cfg["tempco"] = True
        self.cfg["tcn_comp"] = True
        self.cfg["slew_freeze"] = True
        self.cfg["notch_2f0"] = True
        self.cfg["gnss_jammed"] = False
        if self.cfg.get("baseline_mode") == "off":
            self.cfg["baseline_mode"] = "consumer_openloop"
        self.thermal_shock_rem_s = 0.0
        self.vib_burst_rem_s = 0.0
        self.gnss_jam_rem_s = 0.0

    def _stop_guided_demo_locked(self, completed: bool = False) -> bool:
        if not self._demo_active:
            return False
        self._demo_active = False
        self._demo_stage = -1
        hw_changed = False
        for k in ("tempco", "tcn_comp", "slew_freeze", "notch_2f0"):
            if k in self._demo_prev_cfg and self.cfg[k] != self._demo_prev_cfg[k]:
                self.cfg[k] = self._demo_prev_cfg[k]
                if k in ("tempco", "slew_freeze", "notch_2f0"):
                    hw_changed = True
        self.cfg["gnss_jammed"] = False
        self.gnss_jam_rem_s = 0.0
        self.thermal_shock_rem_s = 0.0
        self.vib_burst_rem_s = 0.0
        if completed:
            m = self._demo_metrics
            def _fmt_err(v: float) -> str:
                return f"{v / 1000.0:.2f} km" if v >= 1000.0 else f"{v:.1f} m"
            if self._demo_mode == "vib_slew":
                self._demo_summary = (
                    f"SlewFreeze A/B · Rate RMS ON: {m.get('comp_on_peak_rate_rms', 0.0):.3f} dps · "
                    f"OFF: {m.get('comp_off_peak_rate_rms', 0.0):.3f} dps · "
                    f"Peak Pos ON: {_fmt_err(m.get('comp_on_peak_err_m', 0.0))} · "
                    f"OFF: {_fmt_err(m.get('comp_off_peak_err_m', 0.0))}"
                )
            else:
                self._demo_summary = (
                    f"Peak err · Comp ON: {_fmt_err(m.get('comp_on_peak_err_m', 0.0))} · "
                    f"0xB4+TCN OFF: {_fmt_err(m.get('comp_off_peak_err_m', 0.0))} · "
                    f"Ghost: {_fmt_err(m.get('ghost_peak_err_m', 0.0))} · "
                    f"Peak {m.get('peak_temp_c', 25.0):.1f} °C"
                )
        else:
            self._demo_summary = "Guided Demo stopped — PL registers restored."
        return hw_changed

    def _tick_guided_demo_locked(self) -> None:
        if not self._demo_active:
            return
        d0, d1, d2, d3 = self._demo_stage_durs
        t1 = d0
        t2 = d0 + d1
        t3 = d0 + d1 + d2
        t_tot = d0 + d1 + d2 + d3
        elapsed = time.monotonic() - self._demo_start_mono

        if elapsed >= t_tot:
            if self._stop_guided_demo_locked(completed=True):
                self._hw_dirty = True
            return

        if elapsed < t1:
            target_stage = 0
        elif elapsed < t2:
            target_stage = 1
        elif elapsed < t3:
            target_stage = 2
        else:
            target_stage = 3

        if target_stage != self._demo_stage:
            self._demo_stage = target_stage
            if self._demo_mode == "vib_slew":
                if target_stage == 1:
                    self.vib_burst_rem_s = 12.0
                    if not self.cfg["slew_freeze"]:
                        self.cfg["slew_freeze"] = True
                        self._hw_dirty = True
                elif target_stage == 2:
                    self.cfg["slew_freeze"] = False
                    self.vib_burst_rem_s = max(self.vib_burst_rem_s, 12.0)
                    self._hw_dirty = True
                elif target_stage == 3:
                    self.cfg["slew_freeze"] = True
                    self.vib_burst_rem_s = 0.0
                    self._hw_dirty = True
            else:
                if target_stage == 1:
                    self.thermal_shock_rem_s = 18.0
                    self.gnss_jam_rem_s = 30.0
                    self.cfg["gnss_jammed"] = True
                    if not self.cfg["tempco"] or not self.cfg["tcn_comp"]:
                        self.cfg["tempco"] = True
                        self.cfg["tcn_comp"] = True
                        self._hw_dirty = True
                elif target_stage == 2:
                    self.cfg["tempco"] = False
                    self.cfg["tcn_comp"] = False
                    self.cfg["gnss_jammed"] = True
                    self.thermal_shock_rem_s = max(self.thermal_shock_rem_s, 14.0)
                    self.gnss_jam_rem_s = max(self.gnss_jam_rem_s, 14.0)
                    self._hw_dirty = True
                elif target_stage == 3:
                    self.cfg["tempco"] = True
                    self.cfg["tcn_comp"] = True
                    self.cfg["gnss_jammed"] = False
                    self.thermal_shock_rem_s = 0.0
                    self.gnss_jam_rem_s = 0.0
                    self._hw_dirty = True

        # Keep active fault running across Stages 1 & 2 regardless of Time Warp
        if self._demo_stage in (1, 2):
            if self._demo_mode == "vib_slew":
                self.vib_burst_rem_s = max(self.vib_burst_rem_s, 10.0)
            else:
                self.thermal_shock_rem_s = max(self.thermal_shock_rem_s, 10.0)
                self.gnss_jam_rem_s = max(self.gnss_jam_rem_s, 10.0)
                self.cfg["gnss_jammed"] = True

    def _snapshot_guided_demo_locked(self) -> dict[str, Any]:
        total_s = sum(self._demo_stage_durs)
        phases = self._GUIDED_DEMO_PRESETS.get(self._demo_mode, self._GUIDED_DEMO_PRESETS["thermal_gnss"])
        bands_list = [dict(v) for v in self._demo_bands.values()]
        if not self._demo_active:
            return {
                "active": False,
                "mode": self._demo_mode,
                "stage": -1,
                "total_stages": len(phases),
                "phase_title": "",
                "phase_detail": "",
                "elapsed_s": 0.0,
                "total_s": round(total_s, 1),
                "progress_pct": 0.0,
                "summary": self._demo_summary,
                "bands": bands_list,
            }
        elapsed = min(total_s, max(0.0, time.monotonic() - self._demo_start_mono))
        stg = max(0, min(len(phases) - 1, self._demo_stage))
        title, detail = phases[stg]
        return {
            "active": True,
            "mode": self._demo_mode,
            "stage": stg,
            "total_stages": len(phases),
            "phase_title": title,
            "phase_detail": detail,
            "elapsed_s": round(elapsed, 1),
            "total_s": round(total_s, 1),
            "progress_pct": round(100.0 * elapsed / max(total_s, 1e-6), 1),
            "summary": None,
            "bands": bands_list,
        }

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            reset_needed = False
            hw_needed = False
            if "scenario" in updates and updates["scenario"] in SCENARIO_META:
                if updates["scenario"] != self.cfg["scenario"]:
                    if self._demo_active and self._stop_guided_demo_locked(completed=False):
                        hw_needed = True
                    self.cfg["scenario"] = updates["scenario"]
                    self.cfg["time_warp"] = SCENARIO_META[updates["scenario"]]["default_warp"]
                    reset_needed = True
            if "tier" in updates and updates["tier"] in TIERS:
                if updates["tier"] != self.cfg["tier"]:
                    self.cfg["tier"] = updates["tier"]
                    self.cfg["gyro_params"] = _preset_gyro_params(updates["tier"])
                    hw_needed = True
            if "baseline_mode" in updates and updates["baseline_mode"] in BASELINE_MODES:
                if updates["baseline_mode"] != self.cfg["baseline_mode"]:
                    self.cfg["baseline_mode"] = updates["baseline_mode"]
            if isinstance(updates.get("gyro_params"), dict):
                gp = dict(self.cfg["gyro_params"])
                gp_in = updates["gyro_params"]
                bounds = {
                    "bias_dph": (0.0, 1000.0),
                    "arw_deg_rt_hr": (0.005, 5.0),
                    "bi_dph": (0.01, 200.0),
                    "rrw_deg_hr32": (0.05, 3000.0),
                    "sy_setpoint_pct": (0.0, 0.50),
                }
                changed = False
                for k, (lo, hi) in bounds.items():
                    if k in gp_in:
                        val = float(np.clip(float(gp_in[k]), lo, hi))
                        if abs(val - float(gp.get(k, val))) > 1e-9:
                            gp[k] = val
                            changed = True
                if changed:
                    gp["is_custom"] = True
                    self.cfg["gyro_params"] = gp
                    hw_needed = True
            for bk in (
                "tempco",
                "slew_freeze",
                "notch_2f0",
                "tcn_comp",
                "gnss_jammed",
                "gnss_hold_off",
                "dvl_hold_off",
                "trn_hold_off",
                "gnc_closed_loop",
                "celestial_aiding",
                "flex_notch",
                "dark_lidar_on",
                "mars_eclipse_blackout",
                "endurance_mode",
                "paused",
            ):
                if bk in updates:
                    val = bool(updates[bk])
                    if val != self.cfg[bk]:
                        self.cfg[bk] = val
                        if bk in ("tempco", "slew_freeze", "notch_2f0", "tcn_comp"):
                            hw_needed = True
                        if bk == "gnc_closed_loop" and self.cfg["scenario"] in ("lunar_lander", "booster_rtls"):
                            reset_needed = True
                        if bk == "endurance_mode":
                            reset_needed = True
                            if val and self.cfg["scenario"] in ("booster_rtls", "lunar_lander", "hypersonic_hgv"):
                                self.cfg["time_warp"] = 1
            fdi_reset_needed = False
            if "fdi_arch" in updates and updates["fdi_arch"] in ("tetrad_4", "pentad_5", "dual_box_6"):
                if updates["fdi_arch"] != self.cfg["fdi_arch"]:
                    self.cfg["fdi_arch"] = updates["fdi_arch"]
                    n_g_new = self._multi_fdi_geoms[updates["fdi_arch"]].n_gyros
                    if int(self.cfg.get("kill_gyro_axis", -1)) >= n_g_new:
                        self.cfg["kill_gyro_axis"] = n_g_new - 1
                    if updates["fdi_arch"] != "dual_box_6" and self.cfg.get("fdi_fault_mode") == "box_a":
                        self.cfg["fdi_fault_mode"] = "step"
                    fdi_reset_needed = True
            if "fdi_fault_mode" in updates and updates["fdi_fault_mode"] in ("step", "ramp", "box_a"):
                fm = str(updates["fdi_fault_mode"])
                if fm == "box_a" and self.cfg.get("fdi_arch") != "dual_box_6":
                    fm = "step"
                if fm != self.cfg.get("fdi_fault_mode"):
                    self.cfg["fdi_fault_mode"] = fm
                    fdi_reset_needed = True
            if "kill_gyro_axis" in updates:
                try:
                    ka = int(updates["kill_gyro_axis"])
                except (ValueError, TypeError):
                    ka = None
                n_g_cur = self._multi_fdi_geoms[self.cfg.get("fdi_arch", "tetrad_4")].n_gyros
                if ka is not None and -1 <= ka < n_g_cur:
                    prev_ka = int(self.cfg.get("kill_gyro_axis", -1))
                    prev_fm = str(self.cfg.get("fdi_fault_mode", "step"))
                    self.cfg["kill_gyro_axis"] = ka
                    if ka == -1 and "fdi_fault_mode" not in updates:
                        self.cfg["fdi_fault_mode"] = "step"
                    elif ka >= 0 and prev_fm == "box_a" and "fdi_fault_mode" not in updates:
                        self.cfg["fdi_fault_mode"] = "step"
                    if ka != prev_ka or (ka == -1 and "fdi_fault_mode" not in updates and prev_fm != "step") or (ka >= 0 and prev_fm == "box_a" and "fdi_fault_mode" not in updates):
                        fdi_reset_needed = True
            if fdi_reset_needed:
                self._tetrad_fdi.reset()
                self._fdi_ramp_age_s = 0.0
                self._fdi_multi_cusum = 0.0
                self._fdi_multi_p_accum[:] = 0.0
                self._fdi_multi_isolated_ax = None
                self._fdi_multi_ambiguous = False
                arch_c = str(self.cfg.get("fdi_arch", "tetrad_4"))
                gm_c = self._multi_fdi_geoms[arch_c]
                self._last_tetrad_status = {
                    "arch": arch_c,
                    "n_gyros": gm_c.n_gyros,
                    "parity_dim": gm_c.parity_dim,
                    "fault_mode": str(self.cfg.get("fdi_fault_mode", "step")),
                    "kill_axis": int(self.cfg.get("kill_gyro_axis", -1)),
                    "parity_z": 0.0,
                    "cusum_stat": 0.0,
                    "mode": f"NOMINAL_{gm_c.n_gyros}GYRO",
                    "isolated_axis": None,
                    "faulted_axes": [],
                    "ambiguous": False,
                    "ramp_dps": 0.0,
                    "gdop_active": round(float(gm_c.gdop_nom), 4),
                    "fault_detected": False,
                    "fault_isolated": False,
                    "axes_h": gm_c.H.round(4).tolist(),
                }
            if "boxcar_log2" in updates:
                bk_val = int(updates["boxcar_log2"])
                if bk_val in (0, 9, 11, 13) and bk_val != self.cfg["boxcar_log2"]:
                    self.cfg["boxcar_log2"] = bk_val
                    hw_needed = True
            if "fs_hil_hz" in updates:
                fs_req = float(updates["fs_hil_hz"])
                if fs_req in VALID_FS_HIL_HZ and abs(fs_req - float(self.cfg["fs_hil_hz"])) > 1.0:
                    self.cfg["fs_hil_hz"] = fs_req
                    self._hw_full_reinit = True
                    hw_needed = True
            if "filter_mode" in updates and updates["filter_mode"] in FILTER_LABELS:
                if updates["filter_mode"] != self.cfg["filter_mode"]:
                    self.cfg["filter_mode"] = updates["filter_mode"]
                    if updates["filter_mode"] == "r5f_eskf_ai":
                        reset_needed = True
            if "time_warp" in updates:
                tw = int(updates["time_warp"])
                if tw in (1, 3, 6, 15, 30, 45, 50, 60, 85, 120, 150, 155, 160) or (1 <= tw <= 200):
                    self.cfg["time_warp"] = tw
            if "gnc_wind_mps" in updates:
                self.cfg["gnc_wind_mps"] = float(np.clip(float(updates["gnc_wind_mps"]), 0.0, 45.0))
            if "gnc_wind_az_deg" in updates:
                self.cfg["gnc_wind_az_deg"] = float(updates["gnc_wind_az_deg"]) % 360.0
            if "gnc_thrust_pct" in updates:
                self.cfg["gnc_thrust_pct"] = float(np.clip(float(updates["gnc_thrust_pct"]), -18.0, 18.0))
            if "gnc_isp_pct" in updates:
                self.cfg["gnc_isp_pct"] = float(np.clip(float(updates["gnc_isp_pct"]), -18.0, 18.0))
            if updates.get("action") == "reset":
                if self._demo_active and self._stop_guided_demo_locked(completed=False):
                    hw_needed = True
                reset_needed = True
                self.cfg["paused"] = False
                self.cfg["gnss_jammed"] = False
            elif updates.get("action") == "rewind":
                if self._demo_active and self._stop_guided_demo_locked(completed=False):
                    hw_needed = True
                dur_s = float(self.truth["t"][-1]) if self.truth and "t" in self.truth and len(self.truth["t"]) else 120.0
                default_step = float(np.clip(round(0.10 * dur_s), 5.0, 60.0))
                req_s = float(updates.get("rewind_s", default_step))
                self._pending_rewind_s = max(1.0, req_s)
                self._force_one_chunk = True
            elif updates.get("action") == "seek":
                if self._demo_active and self._stop_guided_demo_locked(completed=False):
                    hw_needed = True
                self._pending_seek_s = max(0.0, float(updates.get("target_t_s", 0.0)))
                self._force_one_chunk = True
            elif updates.get("action") == "guided_fault_demo":
                scale = float(updates.get("guided_demo_scale", 1.0))
                self._start_guided_demo_locked(scale=scale, mode="thermal_gnss")
                reset_needed = True
                hw_needed = True
            elif updates.get("action") == "guided_slew_demo":
                scale = float(updates.get("guided_demo_scale", 1.0))
                self._start_guided_demo_locked(scale=scale, mode="vib_slew")
                reset_needed = True
                hw_needed = True
            elif updates.get("action") == "stop_guided_demo":
                if self._stop_guided_demo_locked(completed=False):
                    hw_needed = True
            elif updates.get("action") == "reset_gyro_params":
                self.cfg["gyro_params"] = _preset_gyro_params(self.cfg["tier"])
                hw_needed = True
            elif updates.get("action") == "thermal_shock":
                self.thermal_cycle_active = False
                self.thermal_shock_rem_s = 18.0
            elif updates.get("action") == "thermal_cycle":
                self.thermal_shock_rem_s = 0.0
                self.thermal_temp_c = 25.0
                self.thermal_cycle_active = True
                self.thermal_cycle_t0 = time.perf_counter()
                self.thermal_cycle_dur_s = max(0.5, min(60.0, float(updates.get("thermal_cycle_dur_s", 14.0))))
                self.cfg["paused"] = False
            elif updates.get("action") == "clear_pl_hist":
                self.hist_pl.clear()
                if self.latest_payload is not None:
                    self.latest_payload["hist_pl"] = []
            elif updates.get("action") == "vib_burst":
                self.vib_burst_rem_s = 5.0
            elif updates.get("action") == "jam_gnss":
                self.gnss_jam_rem_s = 30.0
                self.cfg["gnss_jammed"] = True

            if reset_needed:
                self._reset_mission_flag = True
                self._force_one_chunk = True
            if hw_needed:
                self._hw_dirty = True
            return self._snapshot_cfg_locked()

    def _preload_saved_ftrt_receipts(self) -> None:
        """Seed initial FTRT workbench charts from saved silicon receipts if available on disk."""
        repo_root = Path(__file__).resolve().parents[2]
        at_path = repo_root / "studies" / "ftrt_autotuner_silicon_bench.json"
        wi_path = repo_root / "studies" / "ftrt_ensemble_twin_silicon_bench.json"
        if at_path.is_file():
            try:
                at_raw = json.loads(at_path.read_text(encoding="utf-8"))
                if isinstance(at_raw, dict):
                    at_raw["cached_receipt"] = True
                    self._ftrt_last_autotune = at_raw
                    if isinstance(at_raw.get("r5f_eskf"), dict) and isinstance(at_raw["r5f_eskf"].get("best_params"), dict):
                        self._autotuned_r5f_params = {
                            str(k): float(v) for k, v in at_raw["r5f_eskf"]["best_params"].items()
                        }
                    if isinstance(at_raw.get("cvg_pi"), dict) and isinstance(at_raw["cvg_pi"].get("best_params"), dict):
                        self._autotuned_cvg_params = {
                            str(k): float(v) for k, v in at_raw["cvg_pi"]["best_params"].items()
                        }
            except Exception:
                pass
        if wi_path.is_file():
            try:
                wi_raw = json.loads(wi_path.read_text(encoding="utf-8"))
                if isinstance(wi_raw, dict) and wi_raw.get("epochs"):
                    wi_raw["cached_receipt"] = True
                    self._ftrt_last_whatif = wi_raw
            except Exception:
                pass
        self._reload_saved_envelope_receipts()

    def _reload_saved_envelope_receipts(self) -> None:
        """Load cached live-silicon Epoch-2 and Epoch-3 2D COMMIT envelope grids if present."""
        repo_root = Path(__file__).resolve().parents[2]
        ep2_path = repo_root / "studies" / "ftrt_wind_thrust_envelope_silicon.json"
        ep3_path = repo_root / "studies" / "ftrt_wind_thrust_envelope_ep3_silicon.json"
        if self._ftrt_envelope_ep2 is None and ep2_path.is_file():
            try:
                e2 = json.loads(ep2_path.read_text(encoding="utf-8"))
                if isinstance(e2, dict) and e2.get("branches"):
                    self._ftrt_envelope_ep2 = e2
            except Exception:
                pass
        if self._ftrt_envelope_ep3 is None and ep3_path.is_file():
            try:
                e3 = json.loads(ep3_path.read_text(encoding="utf-8"))
                if isinstance(e3, dict) and e3.get("branches"):
                    self._ftrt_envelope_ep3 = e3
            except Exception:
                pass

    def get_ftrt_status(self, include_results: bool = True) -> dict[str, Any]:
        """Return thread-safe FTRT Autotune / 6-DOF What-If Fan status and latest results."""
        with self._ftrt_lock:
            meta = dict(self._ftrt_status_meta)
            started = meta.pop("_started_mono", None)
            if meta.get("status") == "running" and started is not None:
                meta["elapsed_s"] = round(max(0.0, time.monotonic() - float(started)), 2)
            out: dict[str, Any] = {
                "ok": True,
                "active": bool(self._ftrt_job_active),
                "job_seq": int(self._ftrt_job_seq),
                "active_view": self._ftrt_active_view,
                "has_autotuned_r5f": self._autotuned_r5f_params is not None,
                "autotuned_r5f_params": dict(self._autotuned_r5f_params) if self._autotuned_r5f_params else None,
                "autotuned_cvg_params": dict(self._autotuned_cvg_params) if self._autotuned_cvg_params else None,
                **meta,
            }
            if include_results:
                if self._ftrt_envelope_ep2 is None or self._ftrt_envelope_ep3 is None:
                    self._reload_saved_envelope_receipts()
                out["autotune"] = self._ftrt_last_autotune
                out["whatif"] = self._ftrt_last_whatif
                out["envelope"] = {
                    "ep2": self._ftrt_envelope_ep2,
                    "ep3": self._ftrt_envelope_ep3,
                }
            return out

    def start_ftrt_action(self, req: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Trigger an asynchronous live-silicon (or --mock) hardware autotune or 6-DOF what-if fan."""
        action = str(req.get("action", "")).strip()
        valid_actions = ("autotune_cvg", "autotune_eskf", "autotune_both", "whatif_6dof_fan")
        if action not in valid_actions:
            return {"ok": False, "error": f"Unknown action {action!r}; expected one of {valid_actions}"}, 400

        with self._ftrt_lock:
            if self._ftrt_job_active:
                return {"ok": False, "busy": True, **dict(self._ftrt_status_meta)}, 409
            self._ftrt_job_active = True
            self._ftrt_job_seq += 1
            jseq = self._ftrt_job_seq
            self._ftrt_active_view = "whatif" if action == "whatif_6dof_fan" else "autotune"
            self._ftrt_status_meta = {
                "status": "running",
                "job": action,
                "message": "Pausing live stream & acquiring ZUBoard 1CG bus...",
                "progress_pct": 1.0,
                "elapsed_s": 0.0,
                "error": None,
                "_started_mono": time.monotonic(),
            }

        def _on_progress(msg: str, pct: float) -> None:
            with self._ftrt_lock:
                if self._ftrt_job_seq == jseq:
                    self._ftrt_status_meta["message"] = str(msg)
                    self._ftrt_status_meta["progress_pct"] = round(float(np.clip(pct, 0.0, 100.0)), 1)

        def _worker() -> None:
            t_w0 = time.monotonic()
            try:
                with self._hw_bus_lock:
                    if action in ("autotune_cvg", "autotune_eskf", "autotune_both"):
                        from host.ftrt_silicon_autotuner import run_autotuner_campaign

                        mode_map = {
                            "autotune_cvg": "cvg_pi",
                            "autotune_eskf": "r5f_eskf",
                            "autotune_both": "both",
                        }
                        cvg_evals = int(np.clip(int(req.get("cvg_evals", 42)), 8, 80))
                        r5f_evals = int(np.clip(int(req.get("r5f_evals", 15)), 5, 30))
                        res = run_autotuner_campaign(
                            host=self.host,
                            port=self.port,
                            mock=self.mock,
                            mode=mode_map[action],
                            cvg_evals=cvg_evals,
                            r5f_evals=r5f_evals,
                            fs_hil_hz=125_000.0,
                            shared_client=None if self.mock else self.client,
                            progress_cb=_on_progress,
                        )
                        res["cached_receipt"] = False
                        with self._ftrt_lock:
                            if self._ftrt_last_autotune is not None:
                                merged = dict(self._ftrt_last_autotune)
                                merged.update({k: v for k, v in res.items() if v is not None})
                                merged["cached_receipt"] = False
                            else:
                                merged = res
                            self._ftrt_last_autotune = merged
                            if isinstance(res.get("cvg_pi"), dict):
                                self._autotuned_cvg_params = dict(res["cvg_pi"]["best_params"])
                            if isinstance(res.get("r5f_eskf"), dict):
                                self._autotuned_r5f_params = dict(res["r5f_eskf"]["best_params"])
                            el = round(time.monotonic() - t_w0, 2)
                            if action == "autotune_cvg" and res.get("cvg_pi"):
                                c = res["cvg_pi"]
                                msg_done = (
                                    f"PL CVG Autotuned in {c['wall_s']:.2f}s · Cost {c['initial_cost']:.1f} → "
                                    f"{c['best_cost']:.1f} (-{c['cost_reduction_pct']:.1f}%) · RMSE {c['best_metrics']['rmse_all_dps']:.2f} dps"
                                )
                            elif action == "autotune_eskf" and res.get("r5f_eskf"):
                                r = res["r5f_eskf"]
                                hu = r["heldout_untuned"]["pos_rmse_3d_m"]
                                ha = r["heldout_autotuned"]["pos_rmse_3d_m"]
                                msg_done = (
                                    f"R5F ESKF Autotuned in {r['wall_s']:.2f}s · Held-out 3D Blackout RMSE "
                                    f"{hu:.2f} m → {ha:.2f} m"
                                )
                            else:
                                msg_done = f"Full PL+R5F Silicon Autotune finished in {el:.2f}s"
                            self._ftrt_status_meta = {
                                "status": "done",
                                "job": action,
                                "message": msg_done,
                                "progress_pct": 100.0,
                                "elapsed_s": el,
                                "error": None,
                            }
                    else:
                        from host.ftrt_ensemble_digital_twin import (
                            DEFAULT_DECISION_EPOCHS_S,
                            run_ensemble_digital_twin,
                        )

                        ep_req = str(req.get("epoch", "225")).strip()
                        if ep_req == "all":
                            sel_epochs = DEFAULT_DECISION_EPOCHS_S
                        else:
                            ep_map = {
                                "155": (DEFAULT_DECISION_EPOCHS_S[0],),
                                "225": (DEFAULT_DECISION_EPOCHS_S[1],),
                                "252": (DEFAULT_DECISION_EPOCHS_S[2],),
                            }
                            sel_epochs = ep_map.get(ep_req, (DEFAULT_DECISION_EPOCHS_S[1],))
                        seeds_pb = int(np.clip(int(req.get("seeds_per_branch", 4)), 1, 8))
                        use_tuned = bool(req.get("use_autotuned_nav", True))
                        nav_ovr = self._autotuned_r5f_params if use_tuned else None
                        wind_mps = float(np.clip(float(req.get("wind_gust_shear_mps", 0.0)), 0.0, 60.0))
                        thr_isp_pct = float(np.clip(float(req.get("thrust_isp_disp_pct", 0.0)), 0.0, 22.0))
                        res_wi = run_ensemble_digital_twin(
                            host=self.host,
                            port=self.port,
                            mock=self.mock,
                            seeds_per_branch=seeds_pb,
                            fs_hil_hz=125_000.0,
                            epochs_s=sel_epochs,
                            closed_loop_6dof=bool(req.get("closed_loop_6dof", True)),
                            nav_params_override=nav_ovr,
                            wind_gust_shear_mps=wind_mps,
                            thrust_isp_disp_pct=thr_isp_pct,
                            shared_client=None if self.mock else self.client,
                            progress_cb=_on_progress,
                        )
                        res_wi["cached_receipt"] = False
                        agg = res_wi["aggregate"]
                        ep0 = res_wi["epochs"][0]
                        n_commit = sum(1 for b in ep0["branches"] if b["gate_verdict"] == "COMMIT_TO_PAD")
                        n_br = len(ep0["branches"])
                        el = round(time.monotonic() - t_w0, 2)
                        disp_tag = ""
                        if wind_mps > 0.05 or thr_isp_pct > 0.05:
                            disp_tag = f" [Wind {wind_mps:.0f} m/s · Thrust/Isp ±{thr_isp_pct:.0f}%]"
                        with self._ftrt_lock:
                            self._ftrt_last_whatif = res_wi
                            self._ftrt_status_meta = {
                                "status": "done",
                                "job": action,
                                "message": (
                                    f"6-DOF R5F Fan{disp_tag}: {agg['total_rollouts_executed']} rollouts "
                                    f"({agg['total_simulated_flight_s']:.0f}s sim) in {agg['total_r5f_fan_wall_s']:.2f}s "
                                    f"({agg['aggregate_r5f_ftrt_x']:.1f}× RT) · {n_commit}/{n_br} Branches COMMIT_TO_PAD"
                                ),
                                "progress_pct": 100.0,
                                "elapsed_s": el,
                                "error": None,
                            }
            except Exception as exc:
                with self._ftrt_lock:
                    self._ftrt_status_meta = {
                        "status": "error",
                        "job": action,
                        "message": f"FTRT job failed: {exc}",
                        "progress_pct": 0.0,
                        "elapsed_s": round(time.monotonic() - t_w0, 2),
                        "error": str(exc),
                    }
            finally:
                with self.lock:
                    self._hw_full_reinit = True
                    self._hw_dirty = True
                    if self.cfg.get("filter_mode") == "r5f_eskf_ai":
                        self._need_r5f_reset = True
                with self._ftrt_lock:
                    self._ftrt_job_active = False

        threading.Thread(target=_worker, name=f"ftrt-job-{jseq}", daemon=True).start()
        return self.get_ftrt_status(include_results=False), 202

    def _run_loop(self) -> None:
        while not self.stop_event.is_set():
            t0 = time.perf_counter()
            try:
                # Preload any uncached scenario truth OUTSIDE self.lock so /api/state never stalls during cold builds!
                preload_tr: dict[str, Any] | None = None
                preload_key: tuple[str, bool] | None = None
                with self.lock:
                    if self._reset_mission_flag:
                        sc_req = str(self.cfg["scenario"])
                        ext_req = bool(self.cfg.get("endurance_mode", False))
                        ckey = f"{sc_req}:{'ext' if ext_req else 'std'}"
                        with self._truth_cache_lock:
                            is_cached = ckey in self._truth_cache
                        if not is_cached:
                            preload_key = (sc_req, ext_req)
                if preload_key is not None:
                    preload_tr = self._load_scenario(preload_key[0], endurance=preload_key[1])

                with self.lock:
                    if self._reset_mission_flag:
                        sc_now = str(self.cfg["scenario"])
                        ext_now = bool(self.cfg.get("endurance_mode", False))
                        use_tr = preload_tr if preload_key == (sc_now, ext_now) else None
                        self._reset_mission_locked(preloaded_tr=use_tr)
                    if self._pending_seek_s is not None:
                        self._apply_seek_locked(self._pending_seek_s)
                    elif self._pending_rewind_s is not None:
                        self._apply_rewind_locked(self._pending_rewind_s)
                    self._tick_guided_demo_locked()
                    dwell_end = False
                    if (
                        self.truth
                        and len(self.truth.get("t", ())) > 0
                        and self.idx >= len(self.truth["t"])
                    ):
                        if self.cfg.get("paused", False):
                            self._mission_end_wall_t = None
                        else:
                            now_end = time.monotonic()
                            if self._mission_end_wall_t is None:
                                self._mission_end_wall_t = now_end
                            if (now_end - self._mission_end_wall_t) < 1.2 and self.latest_payload:
                                dwell_end = True
                            else:
                                self._mission_end_wall_t = None
                                self._reset_mission_locked()
                    cfg = self._snapshot_cfg_locked()
                    need_hw_reinit = self._hw_dirty
                    self._hw_dirty = False
                    force_one = self._force_one_chunk
                    self._force_one_chunk = False
                    need_r5f_reset = self._need_r5f_reset
                    self._need_r5f_reset = False
                    r5f_init_idx = int(self.idx)
                    reset_gen_start = self.reset_gen

                if dwell_end:
                    time.sleep(0.06)
                    continue

                if self._ftrt_job_active or (cfg["paused"] and self.latest_payload and not force_one):
                    if self._ftrt_job_active:
                        with self.lock:
                            if need_hw_reinit:
                                self._hw_dirty = True
                            if force_one:
                                self._force_one_chunk = True
                            if need_r5f_reset:
                                self._need_r5f_reset = True
                    time.sleep(0.05)
                    continue

                with self._hw_bus_lock:
                    if need_r5f_reset:
                        tr0 = self.truth
                        k_init = min(max(r5f_init_idx, 0), max(0, len(tr0["t"]) - 1))
                        eff_r5f_tier, _ = _build_effective_tier_cfg(cfg["tier"], cfg["gyro_params"])
                        self._reset_r5f_ipc_nav(
                            cfg["scenario"],
                            tr0["pos_w"][k_init],
                            tr0["vel_w"][k_init],
                            tr0["R_wb"][k_init],
                            tr0["f_b"][k_init],
                            eff_r5f_tier,
                        )

                    payload = self._acquire_chunk(cfg, need_hw_reinit)
                with self.lock:
                    # Drop stale in-flight chunk if a reset or scenario switch happened mid-DMA.
                    if self._reset_mission_flag or self.reset_gen != reset_gen_start:
                        continue
                    self.latest_payload = payload
            except Exception as exc:
                with self.lock:
                    if isinstance(exc, (TimeoutError, OSError)):
                        self._hw_dirty = True
                    self.latest_payload = {
                        "error": str(exc),
                        "seq": self.seq,
                        "reset_gen": self.reset_gen,
                        "cfg": self._snapshot_cfg_locked(),
                        "mode_label": "MOCK" if self.mock else f"LIVE ZUBoard 1CG ({self.host}:{self.port})",
                    }
                time.sleep(0.4)
                continue

            # Pace UI updates cleanly (~10-20 Hz; faster cadence for high FTRT time warps)
            elapsed = time.perf_counter() - t0
            tw_cur = int(cfg.get("time_warp", 1))
            target_period = 0.045 if tw_cur >= 15 else (0.065 if tw_cur >= 6 else 0.095)
            if elapsed < target_period:
                time.sleep(target_period - elapsed)

    def _acquire_chunk(self, cfg: dict[str, Any], need_hw_reinit: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        tr = self.truth
        sc = cfg["scenario"]
        fs_hz = float(tr["fs_hz"])
        dt = 1.0 / fs_hz
        n_total = len(tr["t"])
        tier_cfg, hw_regs = _build_effective_tier_cfg(cfg["tier"], cfg["gyro_params"])
        baseline_mode = cfg.get("baseline_mode", "consumer_openloop")
        ghost_cfg = tier_cfg if baseline_mode == "active_openloop" else TIERS["consumer_mems"]

        # Mission-time chunk per ~100 ms wall refresh scaled by Time Warp (1x..160x)
        warp = int(cfg["time_warp"])
        if warp > 6:
            base_chunk_s = 0.11 * warp
            dma_cap_n = max(4, 2600 // max(self._osr, 1))  # 2600 * 24 = 62,400 <= 65,536 DMA limit
            max_chunk_n = min(dma_cap_n, 480 if warp > 100 else (330 if warp > 60 else 260))
            chunk_n = max(4, min(max_chunk_n, int(round(base_chunk_s * fs_hz))))
        else:
            base_chunk_s = 0.12 * warp
            if sc == "auto" and warp >= 3:
                base_chunk_s = 0.20 * warp
            elif sc in ("bqm", "t38") and warp >= 3:
                base_chunk_s = 0.18 * warp
            elif sc == "flight737":
                base_chunk_s = 0.65 * warp
            elif sc == "submarine":
                base_chunk_s = 1.05 * warp
            elif sc in ("pikes_peak", "stelvio", "sf_ggb") and warp >= 3:
                base_chunk_s = 0.22 * warp
            elif sc in ("booster_rtls", "lunar_lander"):
                base_chunk_s = 0.16 * warp
            elif sc == "satellite":
                base_chunk_s = 0.25 * warp
            chunk_n = max(2, min(48, int(round(base_chunk_s * fs_hz))))

        if self.idx >= n_total:
            # Fallback safety guard if called directly at mission end
            with self.lock:
                self._reset_mission_locked()
            tr = self.truth
            n_total = len(tr["t"])
            need_hw_reinit = True

        i0 = self.idx
        i1 = min(n_total, i0 + chunk_n)
        cnt = i1 - i0
        chunk_dt_s = cnt * dt

        # Update fault-injection state
        prev_temp_c = self.thermal_temp_c
        now_wall = time.perf_counter()
        wall_dt = max(now_wall - self._last_temp_wall_t, 0.04)
        self._last_temp_wall_t = now_wall
        thermal_cycle_pct = 0
        if self.thermal_cycle_active:
            u = (now_wall - self.thermal_cycle_t0) / max(self.thermal_cycle_dur_s, 0.2)
            if u < 0.45:
                self.thermal_temp_c = 25.0 + 30.0 * (u / 0.45)
            elif u < 0.55:
                self.thermal_temp_c = 55.0
            elif u < 1.0:
                self.thermal_temp_c = 55.0 - 30.0 * ((u - 0.55) / 0.45)
            else:
                self.thermal_temp_c = 25.0
                self.thermal_cycle_active = False
            thermal_cycle_pct = int(round(min(100.0, max(0.0, 100.0 * u))))
            dtemp_dt = (self.thermal_temp_c - prev_temp_c) / wall_dt
        elif self.thermal_shock_rem_s > 0.0:
            self.thermal_shock_rem_s = max(0.0, self.thermal_shock_rem_s - chunk_dt_s)
            self.thermal_temp_c = min(55.0, self.thermal_temp_c + 4.0 * chunk_dt_s)
            dtemp_dt = (self.thermal_temp_c - prev_temp_c) / max(chunk_dt_s, 1e-6)
        else:
            # Gentle thermal relaxation back toward ambient 25 C
            self.thermal_temp_c = max(25.0, self.thermal_temp_c - 1.2 * chunk_dt_s)
            dtemp_dt = (self.thermal_temp_c - prev_temp_c) / max(chunk_dt_s, 1e-6)

        vib_active = self.vib_burst_rem_s > 0.0
        if vib_active:
            self.vib_burst_rem_s = max(0.0, self.vib_burst_rem_s - chunk_dt_s)

        if self.gnss_jam_rem_s > 0.0:
            self.gnss_jam_rem_s = max(0.0, self.gnss_jam_rem_s - chunk_dt_s)
            if self.gnss_jam_rem_s <= 0.0:
                with self.lock:
                    self.cfg["gnss_jammed"] = False
                cfg["gnss_jammed"] = False

        w_true_chunk = tr["w_b"][i0:i1] / DEG2RAD  # dps
        f_true_chunk = tr["f_b"][i0:i1].copy()
        f_norm_g = tr["f_g_shock"][i0:i1].copy() if "f_g_shock" in tr else (np.linalg.norm(f_true_chunk, axis=1) / G0)

        # Inject mechanical shock / high-rate kick burst if requested
        w_cmd_dps = w_true_chunk.copy()
        vib_a_extra = np.zeros_like(f_true_chunk)
        if vib_active:
            tt = tr["t"][i0:i1]
            # Continuous high-rate angular kick + chassis vibration (triggers real PL STATUS[4] slew-freeze!)
            kick = 180.0 * np.sin(2.0 * math.pi * 1.2 * tt)
            w_cmd_dps[:, 2] += kick
            w_cmd_dps[:, 0] += 40.0 * np.sin(2.0 * math.pi * 3.5 * tt)
            vib_a_extra = self.rng_accel.normal(0.0, 4.5, size=(cnt, 3))
            f_norm_g = f_norm_g + 2.8 * np.abs(np.sin(2.0 * math.pi * 3.0 * tt))

        if need_hw_reinit:
            req_fs_hil = float(cfg.get("fs_hil_hz", HIL_FS_HZ))
            if self.idx == 0 or self._hw_full_reinit or abs(req_fs_hil - self._fs_hil_hz) > 1.0:
                self._hw_full_reinit = False
                self._program_live_triad(
                    tier_cfg, w_cmd_dps[0], cfg["tempco"], cfg["slew_freeze"], fs_hz,
                    notch_2f0_en=cfg["notch_2f0"], boxcar_log2=cfg["boxcar_log2"],
                    fs_hil_hz=req_fs_hil,
                )
            else:
                self._write_live_tier_regs(
                    tier_cfg, cfg["tempco"], cfg["slew_freeze"], init_mode=False,
                    notch_2f0_en=cfg["notch_2f0"], boxcar_log2=cfg["boxcar_log2"],
                )

        triad_out = self._acquire_triad_rates(
            cfg=cfg,
            tier_cfg=tier_cfg,
            w_cmd_dps=w_cmd_dps,
            f_norm_g=f_norm_g,
            fs_hz=fs_hz,
            warp=warp,
        )
        w_meas_dps = triad_out["w_meas_dps"]
        clq_chunk = triad_out["clq_chunk"]
        sx_chunk = triad_out["sx_chunk"]
        hold_chunk = triad_out["hold_chunk"]
        pll_hz_chunk = triad_out["pll_hz_chunk"]
        tcn_mdph = triad_out["tcn_mdph"]
        status_hex = triad_out["status_hex"]
        hw_ms = triad_out["hw_ms"]
        hw_max_ftrt_x = triad_out["hw_max_ftrt_x"]
        fast_fwd = triad_out["fast_fwd"]


        # Parallel uncompensated Consumer MEMS ghost baseline (for unmistakable A/B visual comparison)
        ghost_res = self.ghost_triad.step_chunk(
            w_cmd_dps, f_norm_g, fs_hz, ghost_cfg, self.thermal_temp_c, False, False, False
        )
        w_ghost_dps = ghost_res["w_dps"]

        # Synthesize 3-axis accelerometer measurements with realistic tier-matched
        # scale-factor ppm, thermal bias shift (mg/C), and Vibration Rectification Error (VRE ~ g_rms^2)
        _ACCEL_SF_PPM = {"stage1_v4_selfcal": 50.0, "tactical_uncal_130": 400.0, "consumer_mems": 2500.0}
        _ACCEL_TC_MG_C = {"stage1_v4_selfcal": 0.05, "tactical_uncal_130": 0.60, "consumer_mems": 3.00}
        _ACCEL_VRE_UG_G2 = {"stage1_v4_selfcal": 0.20, "tactical_uncal_130": 15.0, "consumer_mems": 85.0}
        t_key_acc = cfg["tier"] if cfg["tier"] in _ACCEL_SF_PPM else "stage1_v4_selfcal"
        dT_acc = self.thermal_temp_c - 25.0
        g_rms_sq = np.maximum(f_norm_g - 1.0, 0.0) ** 2 + (4.5**2 if vib_active else 0.0)
        sf_act = 1.0 + _ACCEL_SF_PPM[t_key_acc] * 1e-6 * np.array([1.0, -0.7, 0.5])
        tc_act = (_ACCEL_TC_MG_C[t_key_acc] * 1e-3 * G0 * dT_acc) * np.array([0.8, -0.6, 1.0])
        vre_act = (_ACCEL_VRE_UG_G2[t_key_acc] * 1e-6 * G0 * g_rms_sq)[:, None] * np.array([0.7, 0.5, 0.9])[None, :]
        f_meas_chunk = (
            f_true_chunk * sf_act[None, :]
            + np.array(tier_cfg["accel_bias_mps2"])
            + tc_act[None, :]
            + vre_act
            + self.rng_accel.normal(0.0, tier_cfg["accel_noise_mps2"], f_true_chunk.shape)
            + vib_a_extra
        )
        g_key_acc = t_key_acc if baseline_mode == "active_openloop" else "consumer_mems"
        sf_gh = 1.0 + _ACCEL_SF_PPM[g_key_acc] * 1e-6 * np.array([1.0, -0.7, 0.5])
        tc_gh = (_ACCEL_TC_MG_C[g_key_acc] * 1e-3 * G0 * dT_acc) * np.array([0.8, -0.6, 1.0])
        vre_gh = (_ACCEL_VRE_UG_G2[g_key_acc] * 1e-6 * G0 * g_rms_sq)[:, None] * np.array([0.7, 0.5, 0.9])[None, :]
        f_ghost_chunk = (
            f_true_chunk * sf_gh[None, :]
            + np.array(ghost_cfg["accel_bias_mps2"])
            + tc_gh[None, :]
            + vre_gh
            + self.rng_accel.normal(0.0, ghost_cfg["accel_noise_mps2"], f_true_chunk.shape)
            + vib_a_extra
        )

        # Closed-Loop Booster 14.2/23.8 Hz Structural-Bending Plant & Cascaded RBJ Notch
        # Feeds residual bending rate directly into w_nav_dps when Notch is OFF!
        flex_rate_dps_chunk = np.zeros((cnt, 3), dtype=np.float64)
        booster_flex_stats: dict[str, float | bool] | None = None
        if sc == "booster_rtls":
            flex_notch_on = bool(cfg.get("flex_notch", True))
            t_mid_flex = float(tr["t"][i1 - 1])
            vib_g_flex = booster_vib_profile_g_rms(t_mid_flex)
            vib_exc_g = max(vib_g_flex, 0.35)
            thrust_live = bool(vib_g_flex >= 1.5 or (10.0 <= t_mid_flex <= 45.0) or (t_mid_flex >= 255.0))
            in_sq, out_sq, chat_act_sq, chat_raw_sq = 0.0, 0.0, 0.0, 0.0
            n_sub_flex = max(25, cnt)
            dt_sub_flex = 0.01
            kw_flex = 3.8
            g_scale_deg = 14.0 / 2.4
            wf_hist = np.zeros((n_sub_flex, 2), dtype=np.float64)
            for s_fi in range(n_sub_flex):
                wf = self._booster_flex_plant.step(np.zeros(2, dtype=np.float64), vib_exc_g, thrust_live)
                wf_notched = self._booster_flex_notch.step(wf)
                wf_ctrl = wf_notched if flex_notch_on else wf
                wf_hist[s_fi] = wf_ctrl[:2]
                in_sq += float(np.dot(wf, wf))
                out_sq += float(np.dot(wf_ctrl, wf_ctrl))
                g_act = min(14.0, math.hypot(wf_ctrl[0], wf_ctrl[1]) * kw_flex * g_scale_deg)
                g_raw = min(14.0, math.hypot(wf[0], wf[1]) * kw_flex * g_scale_deg)
                r_act = abs(g_act - self._booster_flex_prev_g_filt) / dt_sub_flex
                r_raw = abs(g_raw - self._booster_flex_prev_g_raw) / dt_sub_flex
                self._booster_flex_prev_g_filt = g_act
                self._booster_flex_prev_g_raw = g_raw
                chat_act_sq += r_act * r_act
                chat_raw_sq += r_raw * r_raw
            flex_in_rms = math.sqrt(in_sq / n_sub_flex) * RAD2DEG
            flex_out_rms = math.sqrt(out_sq / n_sub_flex) * RAD2DEG
            notch_rej_db = (
                20.0 * math.log10(max(flex_out_rms, 1e-6) / max(flex_in_rms, 1e-6))
                if (flex_notch_on and flex_in_rms > 1e-6)
                else 0.0
            )
            chatter_act = math.sqrt(chat_act_sq / n_sub_flex)
            chatter_raw = math.sqrt(chat_raw_sq / n_sub_flex)
            # Couple residual pitch/yaw bending rate straight into the nav gyro stream
            idx_map = np.linspace(0, n_sub_flex - 1, cnt).astype(int)
            flex_rate_dps_chunk[:, 1] = wf_hist[idx_map, 0] * RAD2DEG
            flex_rate_dps_chunk[:, 2] = wf_hist[idx_map, 1] * RAD2DEG
            booster_flex_stats = {
                "flex_notch_on": flex_notch_on,
                "notch_rej_db": round(notch_rej_db, 1),
                "flex_rate_rms_dps": round(flex_out_rms, 2),
                "tvc_chatter_rms_deg_s": round(chatter_act, 1),
                "tvc_chatter_raw_deg_s": round(chatter_raw, 1),
            }

        # Closed-Loop Multi-Gyro Parity-Space FDI (4-Gyro Tetrad 1D | 5-Gyro Pentad 2D | 6-Gyro Dual-Box 3D)
        # Computes actual rate fault leakage w_fdi_leak_dps = H_active^+ @ fault_active into StreamingNavFilter!
        fdi_arch = str(self.cfg.get("fdi_arch", "tetrad_4"))
        fdi_mode = str(self.cfg.get("fdi_fault_mode", "step"))
        geom_m = self._multi_fdi_geoms.get(fdi_arch, self._multi_fdi_geoms["tetrad_4"])
        kill_axis = int(self.cfg.get("kill_gyro_axis", -1))
        if kill_axis >= geom_m.n_gyros:
            kill_axis = -1
        w_fdi_leak_dps = np.zeros((cnt, 3), dtype=np.float64)

        if fdi_arch == "tetrad_4" and fdi_mode == "step":
            if kill_axis < 0 and (self._tetrad_fdi.fault_detected or self._tetrad_fdi.fault_isolated):
                self._tetrad_fdi.clear_fault_latch()
            fdi_out = None
            H4_pinv = np.linalg.pinv(geom_m.H)
            for j_fdi in range(cnt):
                kk_fdi = i0 + j_fdi
                w_rad_k = np.asarray(tr["w_b"][kk_fdi], dtype=np.float64)
                y4_live = self._tetrad_geom.project(w_rad_k)
                fault_vec = np.zeros(4, dtype=np.float64)
                if 0 <= kill_axis <= 3:
                    y4_live = y4_live.copy()
                    y4_live[kill_axis] += 40.0 * DEG2RAD
                    fault_vec[kill_axis] = 40.0
                f_live = np.asarray(tr["f_b"][kk_fdi], dtype=np.float64)
                fdi_out = self._tetrad_fdi.step(y4_live, accel_b=f_live, dt=dt)
                # Only leaks into nav on the single step before isolation (or if unisolated)
                if 0 <= kill_axis <= 3 and not (fdi_out.fault_isolated and fdi_out.isolated_axis == kill_axis):
                    w_fdi_leak_dps[j_fdi] = H4_pinv @ fault_vec
            assert fdi_out is not None
            iso_list = [int(fdi_out.isolated_axis)] if (fdi_out.fault_isolated and fdi_out.isolated_axis is not None) else []
            self._last_tetrad_status = {
                "arch": "tetrad_4",
                "n_gyros": 4,
                "parity_dim": 1,
                "fault_mode": "step",
                "kill_axis": kill_axis,
                "parity_z": round(float(fdi_out.parity_z), 3),
                "cusum_stat": round(float(fdi_out.cusum_stat), 3),
                "mode": str(fdi_out.mode),
                "isolated_axis": fdi_out.isolated_axis,
                "faulted_axes": iso_list,
                "ambiguous": False,
                "ramp_dps": 0.0,
                "gdop_active": round(float(fdi_out.gdop_active), 4),
                "fault_detected": bool(fdi_out.fault_detected),
                "fault_isolated": bool(fdi_out.fault_isolated),
                "axes_h": geom_m.H.round(4).tolist(),
            }
        elif fdi_arch == "dual_box_6" and fdi_mode == "box_a":
            # Complete Box A (axes 0, 1, 2) power/FPGA loss -> Box B (axes 3, 4, 5) takes over at GDOP = sqrt(3)
            self._last_tetrad_status = {
                "arch": "dual_box_6",
                "n_gyros": 6,
                "parity_dim": 3,
                "fault_mode": "box_a",
                "kill_axis": -1,
                "parity_z": 99.9,
                "cusum_stat": 100.0,
                "mode": "BOX_B_ACTIVE_3GYRO",
                "isolated_axis": 0,
                "faulted_axes": [0, 1, 2],
                "ambiguous": False,
                "ramp_dps": 0.0,
                "gdop_active": round(math.sqrt(3.0), 4),
                "fault_detected": True,
                "fault_isolated": True,
                "axes_h": geom_m.H.round(4).tolist(),
            }
        else:
            # Multi-dimensional SVD parity-space FDI for Slow-Ramp (all 3 archs) & Step (5-gyro pentad / 6-gyro dual-box)
            sigma_p = 0.015  # dps
            p_dim = geom_m.parity_dim
            p_z_last = 0.0
            ramp_cur_dps = 0.0
            H_full_pinv = np.linalg.pinv(geom_m.H)
            for j_fdi in range(cnt):
                kk_fdi = i0 + j_fdi
                w_dps_k = np.asarray(tr["w_b"][kk_fdi], dtype=np.float64) * RAD2DEG
                y_n = (geom_m.H @ w_dps_k) + self._fdi_rng.normal(0.0, sigma_p, size=geom_m.n_gyros)
                fault_vec = np.zeros(geom_m.n_gyros, dtype=np.float64)
                if 0 <= kill_axis < geom_m.n_gyros:
                    if fdi_mode == "ramp":
                        self._fdi_ramp_age_s += dt
                        ramp_cur_dps = 0.08 * self._fdi_ramp_age_s
                        y_n[kill_axis] += ramp_cur_dps
                        fault_vec[kill_axis] = ramp_cur_dps
                    else:
                        y_n[kill_axis] += 40.0
                        fault_vec[kill_axis] = 40.0
                pk = geom_m.V @ y_n
                p_z_last = float(np.linalg.norm(pk)) / sigma_p
                if self._fdi_multi_isolated_ax is None and not self._fdi_multi_ambiguous:
                    if p_z_last > 2.2:
                        self._fdi_multi_p_accum[:p_dim] = 0.85 * self._fdi_multi_p_accum[:p_dim] + pk
                    self._fdi_multi_cusum = max(0.0, self._fdi_multi_cusum + (p_z_last - 2.6))
                    trig = (p_z_last > 12.0) if fdi_mode == "step" else (self._fdi_multi_cusum > 10.0)
                    if trig:
                        if p_dim == 1 and fdi_mode == "ramp":
                            # 1D parity theorem: scalar residual detects slow ramp, but all 4 columns have identical |v_k|=0.5!
                            self._fdi_multi_ambiguous = True
                        else:
                            iso_k = geom_m.isolate_from_parity_vec(
                                self._fdi_multi_p_accum[:p_dim], list(range(geom_m.n_gyros)), self._fdi_rng
                            )
                            self._fdi_multi_isolated_ax = int(iso_k)

                # Closed-loop fault leakage: unisolated slow ramp on 4-gyro tetrad leaks directly into nav gyro!
                if 0 <= kill_axis < geom_m.n_gyros:
                    if self._fdi_multi_isolated_ax is None:
                        w_fdi_leak_dps[j_fdi] = H_full_pinv @ fault_vec
                    elif self._fdi_multi_isolated_ax != kill_axis:
                        act_idx = [a for a in range(geom_m.n_gyros) if a != self._fdi_multi_isolated_ax]
                        w_fdi_leak_dps[j_fdi] = np.linalg.pinv(geom_m.H[act_idx]) @ fault_vec[act_idx]

            if self._fdi_multi_ambiguous:
                mode_s = "DETECTED_1D_AMBIGUOUS"
                gdop_s = geom_m.gdop_nom
                faulted = []
                det_b, iso_b = True, False
            elif self._fdi_multi_isolated_ax is not None:
                mode_s = f"RECONFIGURED_{geom_m.n_gyros - 1}GYRO"
                gdop_s = geom_m.gdop_1fault
                faulted = [int(self._fdi_multi_isolated_ax)]
                det_b, iso_b = True, True
            else:
                mode_s = f"NOMINAL_{geom_m.n_gyros}GYRO"
                gdop_s = geom_m.gdop_nom
                faulted = []
                det_b, iso_b = False, False

            self._last_tetrad_status = {
                "arch": fdi_arch,
                "n_gyros": geom_m.n_gyros,
                "parity_dim": p_dim,
                "fault_mode": fdi_mode,
                "kill_axis": kill_axis,
                "parity_z": round(p_z_last, 3),
                "cusum_stat": round(self._fdi_multi_cusum, 3),
                "mode": mode_s,
                "isolated_axis": self._fdi_multi_isolated_ax,
                "faulted_axes": faulted,
                "ambiguous": bool(self._fdi_multi_ambiguous),
                "ramp_dps": round(ramp_cur_dps, 3),
                "gdop_active": round(float(gdop_s), 4),
                "fault_detected": det_b,
                "fault_isolated": iso_b,
                "axes_h": geom_m.H.round(4).tolist(),
            }

        # Step Live Navigation Filter + Uncompensated Ghost Strapdown across the chunk
        gnss_lo, gnss_hi = SCENARIO_META[sc]["gnss_denied_window"]
        assert self.nav is not None
        last_nav = None
        last_lunar_trn = None
        last_lunar_shadow = None
        last_gnss_pos: np.ndarray | None = None
        last_alt_baro: float | None = None
        g_up_flat = np.array([0.0, 0.0, G0])
        center_earth = np.array([0.0, 0.0, -R_EARTH])

        gnc_active = (
            sc in ("lunar_lander", "booster_rtls")
            and bool(cfg.get("gnc_closed_loop", False))
            and self.gnc_plant is not None
        )
        r5f_gnc_live = bool(
            gnc_active
            and cfg["filter_mode"] == "r5f_eskf_ai"
            and sc not in ("satellite", "mars_moi_fleet")
            and not self.mock
            and self.client is not None
            and self.r5f_ready
            and hasattr(self.client, "batch_imu_steps")
        )
        if gnc_active and self.gnc_plant is not None:
            self.gnc_plant.set_live_perturbations(
                wind_gust_mps=float(cfg.get("gnc_wind_mps", 0.0)),
                wind_az_deg=float(cfg.get("gnc_wind_az_deg", 215.0)),
                thrust_delta_pct=float(cfg.get("gnc_thrust_pct", 0.0)),
                isp_delta_pct=float(cfg.get("gnc_isp_pct", 0.0)),
                r5f_nav_coupled=r5f_gnc_live,
            )
        r5f_gnc_stride = max(1, cnt // 12) if r5f_gnc_live else 1
        celestial_en = bool(cfg.get("celestial_aiding", False))
        t_end_sc = float(tr["t"][-1])
        acc_bias_vec = np.array(tier_cfg["accel_bias_mps2"], dtype=np.float64)
        acc_noise_std = float(tier_cfg["accel_noise_mps2"])
        r5f_batch_cmds: list[ImuNavCmd] = []
        r5f_batch_en = bool(
            self.has_tier2_ftrt
            and cfg["filter_mode"] == "r5f_eskf_ai"
            and sc not in ("satellite", "mars_moi_fleet")
            and not gnc_active
            and not self.mock
            and self.client is not None
            and self.r5f_ready
            and hasattr(self.client, "batch_imu_steps")
        )

        for j in range(cnt):
            k = i0 + j
            t_cur = float(tr["t"][k])
            p_true_step = self.gnc_plant.p if gnc_active else tr["pos_w"][k]
            R_true_step = self.gnc_plant.R if gnc_active else tr["R_wb"][k]
            mask_denied = bool(tr["gnss_denied_mask"][k]) if "gnss_denied_mask" in tr else False
            in_denied_zone = (gnss_lo <= t_cur <= gnss_hi) or mask_denied or bool(cfg["gnss_jammed"]) or bool(cfg.get("gnss_hold_off", False))
            gnss_pos = None if in_denied_zone else (p_true_step + self.rng_odo.normal(0.0, 0.45, 3))
            v_odo = None
            trn_shadow = (sc == "lunar_lander") and bool(cfg.get("trn_hold_off", False))
            if "v_b_true" in tr:
                dvl_in_range = (
                    bool(p_true_step[2] <= 6000.0)
                    if (gnc_active and sc == "lunar_lander")
                    else (bool(tr["dvl_valid"][k]) if "dvl_valid" in tr else True)
                )
                if sc == "submarine":
                    dvl_ok = dvl_in_range and (not bool(cfg.get("dvl_hold_off", False)))
                elif sc == "lunar_lander":
                    dvl_ok = dvl_in_range and (not trn_shadow)
                else:
                    dvl_ok = dvl_in_range
                if dvl_ok:
                    v_b_src = (R_true_step.T @ self.gnc_plant.v) if gnc_active else np.asarray(tr["v_b_true"][k], dtype=np.float64)
                    if sc == "submarine":
                        # True 4-beam Janus 3-axis DVL bottom-track velocity [vx, vy, vz] + ocean current jitter
                        v_odo = v_b_src * 1.0015 + self.rng_odo.normal(0.0, [0.08, 0.11, 0.09])
                    elif sc in ("bqm", "t38", "flight737", "wingsuit"):
                        # Wind-corrupted pitot-static airspeed (realistic 8-14 m/s winds aloft + turbulence)
                        w_wind_w = np.array([
                            9.5 * math.cos(0.008 * t_cur),
                            6.5 * math.sin(0.006 * t_cur + 0.7),
                            0.8 * math.sin(0.03 * t_cur),
                        ], dtype=np.float64)
                        v_air_b = v_b_src - (R_true_step.T @ w_wind_w)
                        v_odo = v_air_b + self.rng_odo.normal(0.0, [1.4, 2.2, 1.8])
                    else:
                        v_odo = float(float(v_b_src[0]) * 1.0015 + self.rng_odo.normal(0.0, 0.08))
            alt_baro = (
                None
                if trn_shadow
                else (
                    float((p_true_step[2] if gnc_active else tr["alt_msl"][k]) + self.rng_odo.normal(0.0, 0.35 if sc == "submarine" else 1.2))
                    if "alt_msl" in tr
                    else None
                )
            )
            last_gnss_pos = gnss_pos
            last_alt_baro = alt_baro
            zupt_hint = bool(tr["zupt"][k]) if "zupt" in tr else bool(tr["stop_mask"][k])

            # Remove the intentionally injected kick rate from navigation integration while preserving real gyro distortion,
            # plus closed-loop multi-gyro FDI fault leakage and booster structural-bending flex rate!
            w_res_j = w_meas_dps[j] - w_cmd_dps[j]
            if gnc_active:
                w_nav_dps = (self.gnc_plant.w / DEG2RAD) + w_res_j + w_fdi_leak_dps[j] + flex_rate_dps_chunk[j]
                f_nav_j = self.gnc_plant.f_b + acc_bias_vec + self.rng_accel.normal(0.0, acc_noise_std, 3) + vib_a_extra[j]
            else:
                w_nav_dps = w_true_chunk[j] + w_res_j + w_fdi_leak_dps[j] + flex_rate_dps_chunk[j]
                f_nav_j = f_meas_chunk[j]
            w_g_dps = w_ghost_dps[j] - (w_cmd_dps[j] - w_true_chunk[j])

            # Tightly-coupled Celestial Star-Tracker observation (2 Hz Goldeye G-034 SWIR)
            star_R_meas = None
            star_sig_rad = None
            mars_star_ok = (
                sc == "mars_moi_fleet"
                and (not bool(cfg.get("mars_eclipse_blackout", True)) or not bool(tr["eclipse_mask"][k]))
            )
            if (celestial_en or mars_star_ok) and ((self.nav.step_count % 4) == 0):
                slew_j = float(np.linalg.norm(w_nav_dps))
                obs_star = self.star_tracker.observe(R_true_step, self._last_rate_rms_dps, slew_rate_dps=slew_j)
                star_R_meas = obs_star["R_meas"]
                star_sig_rad = obs_star["sig_rad"]
                self._last_celestial = obs_star["telemetry"]
            elif not celestial_en and not mars_star_ok:
                self._last_celestial = None

            if r5f_gnc_live and self.client is not None:
                r5f_batch_cmds.append(
                    self._build_r5f_ipc_cmd(
                        sc=sc,
                        dt=dt,
                        w_meas_rads=w_nav_dps * DEG2RAD,
                        f_meas_mps2=f_nav_j,
                        gnss_pos=gnss_pos,
                        v_odo_mps=v_odo,
                        alt_baro_m=alt_baro,
                        zupt_hint=zupt_hint,
                    )
                )
                # Keep host shadow nav synced for intermediate sub-steps at ultra-high FTRT warps (120x-150x)
                shadow_nav = self.nav.step(
                    dt=dt,
                    w_meas_rads=w_nav_dps * DEG2RAD,
                    f_meas_mps2=f_nav_j,
                    filter_mode="eskf_ai",
                    tier_cfg=tier_cfg,
                    gnss_pos=gnss_pos,
                    v_odo_mps=v_odo,
                    alt_baro_m=alt_baro,
                    zupt_hint=zupt_hint,
                    p_true=p_true_step,
                    star_R_meas=star_R_meas,
                    star_sig_rad=star_sig_rad,
                )
                if ((j + 1) % r5f_gnc_stride == 0) or (j == cnt - 1):
                    mbs = self.client.batch_imu_steps(
                        r5f_batch_cmds, flush_ai=(j == cnt - 1), last_only=True
                    )
                    r5f_batch_cmds.clear()
                    last_nav = self._decode_r5f_mb_nav(mbs[-1], p_true_step)
                    self.nav.p = last_nav["p"].copy()
                    self.nav.v = last_nav["v"].copy()
                    self.nav.R = last_nav["R"].copy()
                    if "bg" in last_nav:
                        self.nav.bg = last_nav["bg"].copy()
                else:
                    last_nav = shadow_nav
            elif r5f_batch_en and self.client is not None:
                r5f_batch_cmds.append(
                    self._build_r5f_ipc_cmd(
                        sc=sc,
                        dt=dt,
                        w_meas_rads=w_nav_dps * DEG2RAD,
                        f_meas_mps2=f_nav_j,
                        gnss_pos=gnss_pos,
                        v_odo_mps=v_odo,
                        alt_baro_m=alt_baro,
                        zupt_hint=zupt_hint,
                    )
                )
                if j == cnt - 1:
                    mbs = self.client.batch_imu_steps(r5f_batch_cmds, flush_ai=True, last_only=True)
                    last_nav = self._decode_r5f_mb_nav(mbs[-1], p_true_step)
            elif cfg["filter_mode"] == "r5f_eskf_ai" and sc not in ("satellite", "mars_moi_fleet") and not gnc_active and not self.mock and self.client is not None and self.r5f_ready:
                last_nav = self._step_r5f_ipc_nav(
                    sc=sc,
                    dt=dt,
                    w_meas_rads=w_nav_dps * DEG2RAD,
                    f_meas_mps2=f_nav_j,
                    gnss_pos=gnss_pos,
                    v_odo_mps=v_odo,
                    alt_baro_m=alt_baro,
                    zupt_hint=zupt_hint,
                    p_true=p_true_step,
                    wait_for_ack=(j == cnt - 1),
                )
            else:
                eff_mode = "eskf_ai" if cfg["filter_mode"] == "r5f_eskf_ai" else cfg["filter_mode"]
                last_nav = self.nav.step(
                    dt=dt,
                    w_meas_rads=w_nav_dps * DEG2RAD,
                    f_meas_mps2=f_nav_j,
                    filter_mode=eff_mode,
                    tier_cfg=tier_cfg,
                    gnss_pos=gnss_pos,
                    v_odo_mps=v_odo,
                    alt_baro_m=alt_baro,
                    zupt_hint=zupt_hint,
                    p_true=p_true_step,
                    star_R_meas=star_R_meas,
                    star_sig_rad=star_sig_rad,
                )
            if gnc_active and self.gnc_plant is not None:
                k_nxt = min(k + 1, n_total - 1)
                a_ref_k = (tr["vel_w"][k_nxt] - tr["vel_w"][k]) / dt if k_nxt > k else np.zeros(3)
                w_hat_rads = w_nav_dps * DEG2RAD - (np.zeros(3) if cfg["filter_mode"] == "strapdown" else self.nav.bg)
                self.gnc_plant.step(
                    dt=dt,
                    p_ref=tr["pos_w"][k],
                    v_ref=tr["vel_w"][k],
                    a_ref=a_ref_k,
                    R_ref=tr["R_wb"][k],
                    w_ref=tr["w_b"][k],
                    p_hat=last_nav["p"],
                    v_hat=last_nav["v"],
                    R_hat=last_nav["R"],
                    w_hat=w_hat_rads,
                    t_cur=t_cur,
                    t_end=t_end_sc,
                )
            if sc == "lunar_lander" and self.nav_lunar_trn is not None and self.nav_lunar_shadow is not None:
                v_trn_ref = (
                    float(tr["v_b_true"][k, 0] * 1.0015 + self.rng_odo.normal(0.0, 0.08))
                    if bool(tr["dvl_valid"][k])
                    else None
                )
                alt_trn_ref = float(tr["alt_msl"][k] + self.rng_odo.normal(0.0, 1.2))
                last_lunar_trn = self.nav_lunar_trn.step(
                    dt=dt,
                    w_meas_rads=w_nav_dps * DEG2RAD,
                    f_meas_mps2=f_meas_chunk[j],
                    filter_mode="eskf_ai",
                    tier_cfg=tier_cfg,
                    gnss_pos=None,
                    v_odo_mps=v_trn_ref,
                    alt_baro_m=alt_trn_ref,
                    zupt_hint=zupt_hint,
                    p_true=tr["pos_w"][k],
                )
                last_lunar_shadow = self.nav_lunar_shadow.step(
                    dt=dt,
                    w_meas_rads=w_nav_dps * DEG2RAD,
                    f_meas_mps2=f_meas_chunk[j],
                    filter_mode="eskf_ai",
                    tier_cfg=tier_cfg,
                    gnss_pos=None,
                    v_odo_mps=None,
                    alt_baro_m=None,
                    zupt_hint=False,
                    p_true=tr["pos_w"][k],
                )

            # Uncompensated Consumer-MEMS ghost strapdown (2-stage midpoint gravity matching StreamingNavFilter)
            dR_g = _rotvec_to_mat(w_g_dps * DEG2RAD * dt)
            Rg_next = self.ghost_R @ dR_g
            f_gh_w_mid = 0.5 * (self.ghost_R @ f_ghost_chunk[j] + Rg_next @ f_ghost_chunk[j])

            def _ghost_grav_up(p_g: np.ndarray) -> np.ndarray:
                if sc in ("bqm", "t38", "flight737", "satellite"):
                    rv = p_g - center_earth
                    rn = max(float(np.linalg.norm(rv)), 1.0)
                    if sc == "satellite":
                        return (MU_EARTH / (rn * rn)) * (rv / rn)
                    return G0 * (rv / rn)
                if sc == "hypersonic_hgv":
                    h_msl_g = max(0.0, float(p_g[2]) + 702.0)
                    return np.array([0.0, 0.0, G0 * (6371000.0 / (6371000.0 + h_msl_g)) ** 2])
                if sc == "lunar_lander":
                    return np.array([0.0, 0.0, G_MOON])
                if sc == "mars_moi_fleet":
                    return -mars_gravity_accel(p_g, include_j2=True)
                return g_up_flat

            g_loc0 = _ghost_grav_up(self.ghost_p)
            a_g0 = f_gh_w_mid - g_loc0
            p_g_mid = self.ghost_p + 0.5 * self.ghost_v * dt + 0.125 * a_g0 * (dt * dt)
            a_g = f_gh_w_mid - _ghost_grav_up(p_g_mid)
            vg_next = self.ghost_v + a_g * dt
            self.ghost_p = self.ghost_p + 0.5 * (self.ghost_v + vg_next) * dt
            self.ghost_v = vg_next
            self.ghost_R = Rg_next
            if sc in ("bqm", "t38", "flight737", "satellite") and alt_baro is not None:
                rv = self.ghost_p - center_earth
                rn = max(float(np.linalg.norm(rv)), 1.0)
                rhat = rv / rn
                self.ghost_p += 0.04 * (alt_baro - (rn - R_EARTH)) * rhat

            if sc == "startracker":
                # Track pitch/yaw pointing error in arcsec -> pixels (52 arcsec/px)
                e_fpga = Rotation.from_matrix(tr["R_wb"][k].T @ last_nav["R"]).as_rotvec() * 206264.8 / 52.0
                e_ghost = Rotation.from_matrix(tr["R_wb"][k].T @ self.ghost_R).as_rotvec() * 206264.8 / 52.0
                self.star_att_hist.append((float(e_fpga[1]), float(e_fpga[2])))
                self.star_ghost_hist.append((float(e_ghost[1]), float(e_ghost[2])))

        assert last_nav is not None
        self.idx = i1
        self.seq += 1
        k_end = i1 - 1

        return build_chunk_telemetry(
            self,
            cfg=cfg,
            tr=tr,
            sc=sc,
            tier_cfg=tier_cfg,
            hw_regs=hw_regs,
            baseline_mode=baseline_mode,
            k_end=k_end,
            n_total=n_total,
            t0=t0,
            hw_ms=hw_ms,
            hw_max_ftrt_x=hw_max_ftrt_x,
            fast_fwd=fast_fwd,
            fs_hz=fs_hz,
            chunk_dt_s=chunk_dt_s,
            status_hex=status_hex,
            dtemp_dt=dtemp_dt,
            thermal_cycle_pct=thermal_cycle_pct,
            vib_active=vib_active,
            gnss_lo=gnss_lo,
            gnss_hi=gnss_hi,
            gnc_active=gnc_active,
            center_earth=center_earth,
            w_cmd_dps=w_cmd_dps,
            w_meas_dps=w_meas_dps,
            f_true_chunk=f_true_chunk,
            clq_chunk=clq_chunk,
            sx_chunk=sx_chunk,
            hold_chunk=hold_chunk,
            pll_hz_chunk=pll_hz_chunk,
            tcn_mdph=tcn_mdph,
            last_nav=last_nav,
            last_lunar_trn=last_lunar_trn,
            last_lunar_shadow=last_lunar_shadow,
            last_gnss_pos=last_gnss_pos,
            last_alt_baro=last_alt_baro,
            booster_flex_stats=booster_flex_stats,
        )
