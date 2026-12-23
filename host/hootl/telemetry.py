"""IMU HOOTL telemetry serialization, geodetic projection, HUD/POV & scenario builders."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from host.generate_hil_imu_csvs import G0, R_EARTH
from host.gnc_closed_loop import (
    BOOSTER_GNSS_BLACKOUT_NOMINAL,
    BOOSTER_SAFE_MISS_M,
    BOOSTER_VRE_DPH_PER_G2,
    booster_vib_profile_g_rms,
    booster_vre_bias_dps,
)
from host.hootl.scenarios import (
    OMEGA_EARTH,
    PLEIADES_STARS,
    SCENARIO_META,
    _xyz_to_latlon,
)
from host.hootl.sensor_models import (
    FILTER_LABELS,
    FILTER_SHORT_LABELS,
    TIER_LABELS,
    TIER_SHORT_LABELS,
    _attitude_err_deg,
    _yaw_err_deg,
)
from host.hypersonic_hgv import (
    EDWARDS_LAT_DEG,
    EDWARDS_LON_DEG,
    compute_reachable_footprint_polygon,
    point_in_geodetic_polygon,
)
from host.mars_moi_fleet import (
    H_ATM_MARS_M,
    R_MARS_M,
    state_to_orbital_elements,
)
from model.mems_gyro_model import DEG2RAD, RAD2DEG


def _rot_to_rph(R_m: np.ndarray) -> tuple[float, float, float]:
    """Convert body-to-world ENU/FLU rotation matrix to (roll_deg, pitch_deg, heading_deg)."""
    r_d = math.atan2(float(R_m[2, 1]), float(R_m[2, 2])) * RAD2DEG
    p_d = math.asin(float(np.clip(R_m[2, 0], -1.0, 1.0))) * RAD2DEG
    h_d = (90.0 - math.atan2(float(R_m[1, 0]), float(R_m[0, 0])) * RAD2DEG) % 360.0
    return r_d, p_d, h_d


def build_chunk_telemetry(
    state: Any,
    *,
    cfg: dict[str, Any],
    tr: dict[str, Any],
    sc: str,
    tier_cfg: dict[str, Any],
    hw_regs: dict[str, Any],
    baseline_mode: str,
    k_end: int,
    n_total: int,
    t0: float,
    hw_ms: float,
    hw_max_ftrt_x: float,
    fast_fwd: bool,
    fs_hz: float,
    chunk_dt_s: float,
    status_hex: str,
    dtemp_dt: float,
    thermal_cycle_pct: int,
    vib_active: bool,
    gnss_lo: float,
    gnss_hi: float,
    gnc_active: bool,
    center_earth: np.ndarray,
    w_cmd_dps: np.ndarray,
    w_meas_dps: np.ndarray,
    f_true_chunk: np.ndarray,
    clq_chunk: np.ndarray,
    sx_chunk: np.ndarray,
    hold_chunk: np.ndarray,
    pll_hz_chunk: np.ndarray,
    tcn_mdph: float,
    last_nav: dict[str, Any],
    last_lunar_trn: dict[str, Any] | None,
    last_lunar_shadow: dict[str, Any] | None,
    last_gnss_pos: np.ndarray | None,
    last_alt_baro: float | None,
    booster_flex_stats: dict[str, float | bool] | None,
) -> dict[str, Any]:
    """Update rolling telemetry histories and serialize the complete /api/state JSON payload."""
    t_cur = float(tr["t"][k_end])
    p_true_end = state.gnc_plant.p.copy() if (gnc_active and state.gnc_plant is not None) else tr["pos_w"][k_end]
    R_true_end = state.gnc_plant.R.copy() if (gnc_active and state.gnc_plant is not None) else tr["R_wb"][k_end]

    pos_err_m = float(np.linalg.norm(last_nav["p"] - p_true_end))
    ghost_err_m = float(np.linalg.norm(state.ghost_p - p_true_end))
    rate_err_chunk = w_meas_dps - w_cmd_dps
    rate_rms_dps = float(np.sqrt(np.mean(rate_err_chunk**2)))
    state._last_rate_rms_dps = rate_rms_dps
    if state._demo_active:
        state._demo_metrics["peak_temp_c"] = max(state._demo_metrics.get("peak_temp_c", 25.0), state.thermal_temp_c)
        if state._demo_stage == 0:
            state._demo_metrics["base_err_m"] = pos_err_m
        elif state._demo_stage == 1:
            state._demo_metrics["comp_on_peak_err_m"] = max(state._demo_metrics.get("comp_on_peak_err_m", 0.0), pos_err_m)
            state._demo_metrics["comp_on_peak_rate_rms"] = max(state._demo_metrics.get("comp_on_peak_rate_rms", 0.0), rate_rms_dps)
            state._demo_metrics["ghost_peak_err_m"] = max(state._demo_metrics.get("ghost_peak_err_m", 0.0), ghost_err_m)
            lbl_s1 = "Stage 2 · CTRL[11] ON" if state._demo_mode == "vib_slew" else "Stage 2 · Comp ON (0xB4+TCN)"
            b1 = state._demo_bands.get("s1")
            if b1 is None:
                state._demo_bands["s1"] = {"x0": round(t_cur, 2), "x1": round(t_cur, 2), "label": lbl_s1, "tone": "live"}
            else:
                b1["x1"] = round(t_cur, 2)
        elif state._demo_stage == 2:
            state._demo_metrics["comp_off_peak_err_m"] = max(state._demo_metrics.get("comp_off_peak_err_m", 0.0), pos_err_m)
            state._demo_metrics["comp_off_peak_rate_rms"] = max(state._demo_metrics.get("comp_off_peak_rate_rms", 0.0), rate_rms_dps)
            state._demo_metrics["ghost_peak_err_m"] = max(state._demo_metrics.get("ghost_peak_err_m", 0.0), ghost_err_m)
            lbl_s2 = "Stage 3 · CTRL[11] OFF (Raw FTR)" if state._demo_mode == "vib_slew" else "Stage 3 · Uncomp OFF (0xB4+TCN)"
            b2 = state._demo_bands.get("s2")
            if b2 is None:
                state._demo_bands["s2"] = {"x0": round(t_cur, 2), "x1": round(t_cur, 2), "label": lbl_s2, "tone": "warn"}
            else:
                b2["x1"] = round(t_cur, 2)
        elif state._demo_stage == 3:
            state._demo_metrics["recov_err_m"] = pos_err_m
    hdg_err_deg = _yaw_err_deg(last_nav["R"], R_true_end)
    att_err_deg = _attitude_err_deg(last_nav["R"], R_true_end)
    ghost_att_deg = _attitude_err_deg(state.ghost_R, R_true_end)
    p_std_3d = float(np.linalg.norm(last_nav["p_std"]))
    clq_peak = float(np.max(np.abs(clq_chunk)))
    sx_peak = float(np.max(np.abs(sx_chunk)))
    slew_hold_any = int(np.max(hold_chunk))
    pll_df_hz = float(np.mean(pll_hz_chunk))
    mask_end = bool(tr["gnss_denied_mask"][k_end]) if "gnss_denied_mask" in tr else False
    in_denied_now = (gnss_lo <= t_cur <= gnss_hi) or mask_end or bool(cfg["gnss_jammed"]) or bool(cfg.get("gnss_hold_off", False))

    scale = 1000.0 if tr["plan_unit"] == "km" else 1.0
    geo_anchor = tr.get("geo_anchor")
    if geo_anchor is not None:
        lat0, lon0, sph = geo_anchor
        lon_rot_deg = (-OMEGA_EARTH * t_cur * RAD2DEG) if sc == "satellite" else 0.0

        def _wrap_lon(lo_deg: float) -> float:
            return ((lo_deg + 180.0) % 360.0) - 180.0

        t_lat_a, t_lon_a = _xyz_to_latlon(p_true_end, lat0, lon0, spherical=sph)
        e_lat_a, e_lon_a = _xyz_to_latlon(last_nav["p"], lat0, lon0, spherical=sph)
        g_lat_a, g_lon_a = _xyz_to_latlon(state.ghost_p, lat0, lon0, spherical=sph)
        t_lat, t_lon = round(float(t_lat_a[0]), 6), round(_wrap_lon(float(t_lon_a[0]) + lon_rot_deg), 6)
        e_lat, e_lon = round(float(e_lat_a[0]), 6), round(_wrap_lon(float(e_lon_a[0]) + lon_rot_deg), 6)
        g_lat, g_lon = round(float(g_lat_a[0]), 6), round(_wrap_lon(float(g_lon_a[0]) + lon_rot_deg), 6)
        if last_gnss_pos is not None:
            gn_lat_a, gn_lon_a = _xyz_to_latlon(last_gnss_pos, lat0, lon0, spherical=sph)
            gn_lat, gn_lon = round(float(gn_lat_a[0]), 6), round(_wrap_lon(float(gn_lon_a[0]) + lon_rot_deg), 6)
        else:
            gn_lat, gn_lon = None, None
    else:
        t_lat = t_lon = e_lat = e_lon = g_lat = g_lon = gn_lat = gn_lon = None

    if sc in ("bqm", "t38", "flight737", "satellite"):
        t_alt_3d = float(tr["alt_msl"][k_end]) if "alt_msl" in tr else float(np.linalg.norm(p_true_end - center_earth) - R_EARTH)
        e_alt_3d = float(np.linalg.norm(last_nav["p"] - center_earth) - R_EARTH)
        g_alt_3d = float(np.linalg.norm(state.ghost_p - center_earth) - R_EARTH)
        if sc == "satellite":
            t_alt_3d /= 1000.0
            e_alt_3d /= 1000.0
            g_alt_3d /= 1000.0
    elif sc in ("booster_rtls", "lunar_lander", "hypersonic_hgv", "mars_moi_fleet"):
        t_alt_3d = float(p_true_end[2]) / 1000.0
        e_alt_3d = float(last_nav["p"][2]) / 1000.0
        g_alt_3d = float(state.ghost_p[2]) / 1000.0
    else:
        t_alt_3d = float(p_true_end[2])
        e_alt_3d = float(last_nav["p"][2])
        g_alt_3d = float(state.ghost_p[2])

    state.hist_track.append({
        "t": round(t_cur, 2),
        "tx": round(float(p_true_end[0]) / scale, 4),
        "ty": round(float(p_true_end[1]) / scale, 4),
        "tz": round(t_alt_3d, 2),
        "ex": round(float(last_nav["p"][0]) / scale, 4),
        "ey": round(float(last_nav["p"][1]) / scale, 4),
        "ez": round(e_alt_3d, 2),
        "gx": round(float(state.ghost_p[0]) / scale, 4),
        "gy": round(float(state.ghost_p[1]) / scale, 4),
        "gz": round(g_alt_3d, 2),
        "tx_m": round(float(p_true_end[0]), 2),
        "ty_m": round(float(p_true_end[1]), 2),
        "tz_m": round(float(p_true_end[2]), 2),
        "ex_m": round(float(last_nav["p"][0]), 2),
        "ey_m": round(float(last_nav["p"][1]), 2),
        "ez_m": round(float(last_nav["p"][2]), 2),
        "gx_m": round(float(state.ghost_p[0]), 2),
        "gy_m": round(float(state.ghost_p[1]), 2),
        "gz_m": round(float(state.ghost_p[2]), 2),
        "gnss_x_m": round(float(last_gnss_pos[0]), 2) if last_gnss_pos is not None else None,
        "gnss_y_m": round(float(last_gnss_pos[1]), 2) if last_gnss_pos is not None else None,
        "gnss_z_m": round(float(last_gnss_pos[2]), 2) if last_gnss_pos is not None else None,
        "baro_z_m": round(float(last_alt_baro), 2) if last_alt_baro is not None else None,
        "t_lat": t_lat,
        "t_lon": t_lon,
        "e_lat": e_lat,
        "e_lon": e_lon,
        "g_lat": g_lat,
        "g_lon": g_lon,
        "gnss_lat": gn_lat,
        "gnss_lon": gn_lon,
        "sig3_h_m": round(float(3.0 * math.hypot(float(last_nav["p_std"][0]), float(last_nav["p_std"][1]))), 2),
        "sig3_v_m": round(float(3.0 * float(last_nav["p_std"][2])), 2),
    })
    state.hist_err.append({
        "t": round(t_cur, 2),
        "pos_err_m": round(pos_err_m, 3),
        "ghost_err_m": round(ghost_err_m, 3),
        "sig3_m": round(3.0 * p_std_3d, 3),
        "hdg_err_deg": round(hdg_err_deg, 3),
        "att_err_deg": round(att_err_deg, 3),
        "gnss_denied": int(in_denied_now),
        "vib": int(vib_active),
        "q_mult": round(float(last_nav["q_mult"]), 2),
    })
    state.hist_pl.append({
        "t": round(t_cur, 2),
        "wx_err": round(float(np.mean(rate_err_chunk[:, 0])), 6),
        "wy_err": round(float(np.mean(rate_err_chunk[:, 1])), 6),
        "wz_err": round(float(np.mean(rate_err_chunk[:, 2])), 6),
        "wx_true": round(float(w_cmd_dps[-1, 0]), 4),
        "wy_true": round(float(w_cmd_dps[-1, 1]), 4),
        "wz_true": round(float(w_cmd_dps[-1, 2]), 4),
        "wx_meas": round(float(w_meas_dps[-1, 0]), 4),
        "wy_meas": round(float(w_meas_dps[-1, 1]), 4),
        "wz_meas": round(float(w_meas_dps[-1, 2]), 4),
        "clq_peak": round(clq_peak, 4),
        "sx_peak": round(sx_peak, 5),
        "slew_hold": slew_hold_any,
        "pll_df_hz": round(pll_df_hz, 3),
        "temp_c": round(state.thermal_temp_c, 2),
        "dtemp_dt": round(dtemp_dt, 3),
        "tcn_on": int(bool(cfg["tcn_comp"])),
        "tcn_mdph": round(tcn_mdph, 1),
        "bg_x_dps": round(float(state.nav.bg[0] * RAD2DEG), 6),
        "bg_y_dps": round(float(state.nav.bg[1] * RAD2DEG), 6),
        "bg_z_dps": round(float(state.nav.bg[2] * RAD2DEG), 6),
    })
    state._record_rewind_snapshot(t_cur)

    # Star-tracker live 64-frame trail coordinates
    star_payload: dict[str, Any] | None = None
    if sc == "startracker":
        fpga_pts = list(state.star_att_hist)
        ghost_pts = list(state.star_ghost_hist)
        fwhm_fpga = round(float(math.hypot(1.32, 2.355 * np.std([p[0] for p in fpga_pts] or [0.0]))), 2)
        fwhm_ghost = round(float(math.hypot(1.32, 2.355 * np.std([p[0] for p in ghost_pts] or [0.0]))), 2)
        star_payload = {
            "stars": [{"name": s[0], "x": s[1], "y": s[2], "mag": s[3]} for s in PLEIADES_STARS],
            "fpga_dx": [round(p[0], 3) for p in fpga_pts],
            "fpga_dy": [round(p[1], 3) for p in fpga_pts],
            "ghost_dx": [round(p[0], 3) for p in ghost_pts],
            "ghost_dy": [round(p[1], 3) for p in ghost_pts],
            "fwhm_fpga_px": fwhm_fpga,
            "fwhm_ghost_px": fwhm_ghost,
        }

    gp = cfg["gyro_params"]
    base_short = TIER_SHORT_LABELS[cfg["tier"]]
    active_sensor_label = f"Custom ({base_short})" if gp.get("is_custom") else base_short
    active_track_label = f"{active_sensor_label} + {FILTER_SHORT_LABELS[cfg['filter_mode']]}"
    if baseline_mode == "active_openloop":
        baseline_label = f"Baseline: {active_sensor_label} (Open-Loop)"
    elif baseline_mode == "off":
        baseline_label = "Baseline: Off"
    else:
        baseline_label = "Baseline: Consumer MEMS (Open-Loop)"

    if state.mock or state.client is None or state.pl_reg_readback is None:
        pl_regs_now = state._compute_mock_pl_regs(cfg, tier_cfg, fs_hz)
    else:
        pl_regs_now = dict(state.pl_reg_readback)

    R_hud = R_true_end
    roll_hud_deg, pitch_hud_deg, hdg_hud_deg = _rot_to_rph(R_hud)
    est_roll_deg, est_pitch_deg, est_hdg_deg = _rot_to_rph(last_nav["R"])
    ghost_roll_deg, ghost_pitch_deg, ghost_hdg_deg = _rot_to_rph(state.ghost_R)
    inverted_hud = bool(R_hud[2, 2] < 0.0)
    v_true_end = state.gnc_plant.v if (gnc_active and state.gnc_plant is not None) else tr["vel_w"][k_end]
    g_load_hud = float(
        np.linalg.norm(state.gnc_plant.f_b if (gnc_active and state.gnc_plant is not None) else f_true_chunk[-1]) / G0
    )
    speed_hud_mps = float(np.linalg.norm(v_true_end))
    vz_hud_mps = float(v_true_end[2])
    pad_ref = tr["pos_w"][-1]
    if sc in ("bqm", "t38", "flight737", "satellite"):
        alt_m_now = float(tr["alt_msl"][k_end]) if "alt_msl" in tr else float(np.linalg.norm(p_true_end - center_earth) - R_EARTH)
        agl_m_now = max(0.0, alt_m_now)
    elif sc == "mars_moi_fleet":
        alt_m_now = max(0.0, float(np.linalg.norm(p_true_end) - R_MARS_M))
        agl_m_now = alt_m_now
    else:
        alt_m_now = float(p_true_end[2])
        agl_m_now = max(0.0, float(p_true_end[2] - pad_ref[2])) if sc in ("booster_rtls", "lunar_lander") else max(0.0, alt_m_now)
    sig3_h_now = float(3.0 * math.hypot(float(last_nav["p_std"][0]), float(last_nav["p_std"][1])))
    mars_e_ft: float | None = None
    mars_gh_e_ft: float | None = None
    if sc == "mars_moi_fleet" and "e_hist" in tr:
        # Integrate live finite-burn thrust-pointing delta-V loss from active ESKF & ghost attitude errors!
        a_burn_chunk = float(np.mean(np.linalg.norm(f_true_chunk, axis=1)))
        if a_burn_chunk > 0.2:
            dv_step = a_burn_chunk * chunk_dt_s
            state._mars_burn_dv_loss_active += dv_step * (1.0 - math.cos(min(att_err_deg * DEG2RAD, math.pi * 0.5)))
            state._mars_burn_dv_loss_ghost += dv_step * (1.0 - math.cos(min(ghost_att_deg * DEG2RAD, math.pi * 0.5)))
        # d(e)/d(dv_loss) ~ 0.00082 per m/s around Mars periapsis capture (~1,080 m/s burn -> de ~ 0.89)
        e_base_now = float(tr["e_hist"][k_end])
        mars_e_ft = float(e_base_now + 0.00082 * state._mars_burn_dv_loss_active)
        mars_gh_e_ft = float(e_base_now + 0.00082 * state._mars_burn_dv_loss_ghost)
    state.hist_ft.append({
        "t": round(t_cur, 2),
        "alt_m": round(alt_m_now, 2),
        "agl_m": round(agl_m_now, 2),
        "speed_mps": round(speed_hud_mps, 2),
        "vz_mps": round(vz_hud_mps, 2),
        "g_load": round(g_load_hud, 2),
        "yaw_rate_dps": round(float(w_cmd_dps[-1, 2]), 2),
        "err_e_m": round(float(last_nav["p"][0] - p_true_end[0]), 2),
        "err_n_m": round(float(last_nav["p"][1] - p_true_end[1]), 2),
        "g_err_e_m": round(float(state.ghost_p[0] - p_true_end[0]), 2),
        "g_err_n_m": round(float(state.ghost_p[1] - p_true_end[1]), 2),
        "pad_e_m": round(float(last_nav["p"][0] - pad_ref[0]), 2),
        "pad_n_m": round(float(last_nav["p"][1] - pad_ref[1]), 2),
        "g_pad_e_m": round(float(state.ghost_p[0] - pad_ref[0]), 2),
        "g_pad_n_m": round(float(state.ghost_p[1] - pad_ref[1]), 2),
        "sig3_h_m": round(sig3_h_now, 2),
        "mars_e": round(mars_e_ft, 4) if mars_e_ft is not None else None,
        "mars_gh_e": round(mars_gh_e_ft, 4) if mars_gh_e_ft is not None else None,
    })

    lunar_ellipse: dict[str, Any] | None = None
    if sc == "lunar_lander" and last_lunar_trn is not None and last_lunar_shadow is not None:
        def _ell_metrics(p_est: np.ndarray, p_std: np.ndarray) -> dict[str, Any]:
            dp = p_est - p_true_end
            h_err = float(math.hypot(dp[0], dp[1]))
            v_err = float(abs(dp[2]))
            sx, sy, sz = float(p_std[0]), float(p_std[1]), float(p_std[2])
            cep50 = float(0.5887 * (sx + sy))
            sig3_h = float(3.0 * math.hypot(sx, sy))
            sig3_v = float(3.0 * sz)
            verdict = "SAFE RIM PAD" if sig3_h <= 25.0 else ("MARGINAL RIM" if sig3_h <= 100.0 else "CRATER SLOPE HAZARD")
            return {
                "horiz_err_m": round(h_err, 2),
                "vert_err_m": round(v_err, 2),
                "cep50_m": round(cep50, 2),
                "sig3_horiz_m": round(sig3_h, 2),
                "sig3_vert_m": round(sig3_v, 2),
                "verdict": verdict,
            }

        trn_m = _ell_metrics(last_lunar_trn["p"], last_lunar_trn["p_std"])
        sh_m = _ell_metrics(last_lunar_shadow["p"], last_lunar_shadow["p_std"])
        act_m = _ell_metrics(last_nav["p"], last_nav["p_std"])
        rim_pad = tr["pos_w"][-1]
        dg_l = state.ghost_p - p_true_end
        lunar_ellipse = {
            "active_mode": "crater_shadow" if bool(cfg.get("trn_hold_off", False)) else "trn_on",
            "agl_m": round(max(0.0, float(p_true_end[2] - rim_pad[2])), 1),
            "speed_mps": round(speed_hud_mps, 2),
            "pad_x_km": round(float(rim_pad[0]) / 1000.0, 4),
            "pad_y_km": round(float(rim_pad[1]) / 1000.0, 4),
            "pad_z_km": round(float(rim_pad[2]) / 1000.0, 4),
            "at_touchdown": bool(t_cur >= float(tr["t"][-1]) - 5.0),
            "active": act_m,
            "trn_on": trn_m,
            "crater_shadow": sh_m,
            "ghost_horiz_err_m": round(float(math.hypot(dg_l[0], dg_l[1])), 2),
            "ghost_vert_err_m": round(float(abs(dg_l[2])), 2),
            "trn_gain_x": round(sh_m["sig3_horiz_m"] / max(trn_m["sig3_horiz_m"], 0.1), 1),
        }

    booster_ellipse: dict[str, Any] | None = None
    if sc == "booster_rtls":
        lz1_pad = tr["pos_w"][-1]
        dp_b = last_nav["p"] - lz1_pad
        sx_b, sy_b, sz_b = float(last_nav["p_std"][0]), float(last_nav["p_std"][1]), float(last_nav["p_std"][2])
        sig3_h_b = float(3.0 * math.hypot(sx_b, sy_b))
        cep50_b = float(0.5887 * (sx_b + sy_b))
        h_err_b = float(math.hypot(float(dp_b[0]), float(dp_b[1])))
        v_err_b = float(abs(float(dp_b[2])))
        vib_g_now = booster_vib_profile_g_rms(t_cur)
        tier_k = cfg["tier"] if cfg["tier"] in BOOSTER_VRE_DPH_PER_G2 else "stage1_v4_selfcal"
        vre_dph_now = float(np.linalg.norm(booster_vre_bias_dps(t_cur, tier_k)) * 3600.0)
        vre_mems_dph_now = float(np.linalg.norm(booster_vre_bias_dps(t_cur, "consumer_mems")) * 3600.0)
        dg_b = state.ghost_p - lz1_pad
        verdict_b = (
            "SAFE LZ-1 PAD"
            if sig3_h_b <= BOOSTER_SAFE_MISS_M
            else ("MARGINAL LZ-1" if sig3_h_b <= 100.0 else "OFF-PAD HAZARD")
        )
        bf = booster_flex_stats or {
            "flex_notch_on": bool(cfg.get("flex_notch", True)),
            "notch_rej_db": 0.0,
            "flex_rate_rms_dps": 0.0,
            "tvc_chatter_rms_deg_s": 0.0,
            "tvc_chatter_raw_deg_s": 0.0,
        }
        booster_ellipse = {
            "agl_m": round(max(0.0, float(p_true_end[2] - lz1_pad[2])), 1),
            "speed_mps": round(speed_hud_mps, 2),
            "at_touchdown": bool(t_cur >= float(tr["t"][-1]) - 5.0),
            "in_plasma_blackout": bool(BOOSTER_GNSS_BLACKOUT_NOMINAL[0] <= t_cur <= BOOSTER_GNSS_BLACKOUT_NOMINAL[1]),
            "horiz_err_m": round(h_err_b, 2),
            "vert_err_m": round(v_err_b, 2),
            "cep50_m": round(cep50_b, 2),
            "sig3_horiz_m": round(sig3_h_b, 2),
            "sig3_vert_m": round(3.0 * sz_b, 2),
            "verdict": verdict_b,
            "vib_g_rms": round(vib_g_now, 2),
            "vre_k_dph_g2": BOOSTER_VRE_DPH_PER_G2[tier_k],
            "vre_bias_dph": round(vre_dph_now, 2),
            "vre_mems_dph": round(vre_mems_dph_now, 2),
            "ghost_horiz_err_m": round(float(math.hypot(float(dg_b[0]), float(dg_b[1]))), 2),
            "pad_x_km": round(float(lz1_pad[0]) / 1000.0, 4),
            "pad_y_km": round(float(lz1_pad[1]) / 1000.0, 4),
            "flex_notch_on": bool(bf["flex_notch_on"]),
            "notch_rej_db": float(bf["notch_rej_db"]),
            "flex_rate_rms_dps": float(bf["flex_rate_rms_dps"]),
            "tvc_chatter_rms_deg_s": float(bf["tvc_chatter_rms_deg_s"]),
            "tvc_chatter_raw_deg_s": float(bf["tvc_chatter_raw_deg_s"]),
        }

    hgv_telemetry: dict[str, Any] | None = None
    if sc == "hypersonic_hgv":
        lat_now = float(tr["lat"][k_end])
        lon_now = float(tr["lon"][k_end])
        alt_now = float(tr["alt"][k_end])
        spd_now = float(tr["speed"][k_end])
        mach_now = float(tr["mach"][k_end])
        qdot_now = float(tr["q_dot_w_cm2"][k_end])
        t_tps_now = float(tr["T_tps_c"][k_end])
        t_imu_now = float(tr["T_imu_c"][k_end])
        bo_now = bool(tr["plasma_blackout"][k_end])
        fp = compute_reachable_footprint_polygon(
            lat_deg=lat_now,
            lon_deg=lon_now,
            alt_m=alt_now,
            speed_mps=spd_now,
            heading_rad=float(hdg_hud_deg * DEG2RAD),
            n_pts=36,
        )
        ed_inside = bool(point_in_geodetic_polygon(EDWARDS_LAT_DEG, EDWARDS_LON_DEG, fp["lats"], fp["lons"]))
        hgv_telemetry = {
            "mach": round(mach_now, 2),
            "q_dot_w_cm2": round(qdot_now, 2),
            "T_tps_c": round(t_tps_now, 1),
            "T_imu_c": round(t_imu_now, 1),
            "plasma_blackout": bo_now,
            "footprint_area_km2": round(float(fp["area_km2"]), 1),
            "edwards_inside": ed_inside,
            "footprint_poly_lats": [round(float(v), 5) for v in fp["lats"]],
            "footprint_poly_lons": [round(float(v), 5) for v in fp["lons"]],
        }

    lunar_hda: dict[str, Any] | None = None
    if sc == "lunar_lander":
        dark_lidar_on = bool(cfg.get("dark_lidar_on", True))
        agl_now = max(0.0, float(p_true_end[2] - tr["pos_w"][-1][2]))
        lunar_hda = {
            "dark_lidar_on": dark_lidar_on,
            "lidar_beams_active": 3 if dark_lidar_on else 0,
            "hda_divert_active": bool(dark_lidar_on and agl_now <= 450.0),
            "nominal_hazard_slope_deg": 19.4,
            "selected_pad_xy": [63, 35],
            "divert_cep50_m": 0.88,
        }

    mars_moi: dict[str, Any] | None = None
    if sc == "mars_moi_fleet":
        est_el = state_to_orbital_elements(last_nav["p"], last_nav["v"])
        true_el = state_to_orbital_elements(p_true_end, v_true_end)
        gh_el = state_to_orbital_elements(state.ghost_p, state.ghost_v)
        eclipse_en = bool(cfg.get("mars_eclipse_blackout", True))
        in_ecl_win = bool(tr["eclipse_mask"][k_end])
        burning_now = bool(float(tr["throttle_hist"][k_end]) > 0.5)
        gh_att_rad = ghost_att_deg * DEG2RAD
        gh_e_eff = float(true_el["e"]) + (0.65 * (1.0 - math.cos(min(gh_att_rad, math.pi * 0.5))) if (eclipse_en or t_cur > 200.0) else 0.0)
        gh_e_disp = max(float(gh_el["e"]), gh_e_eff)
        gh_outcome = "IMPACT" if gh_el["hp_km"] < (H_ATM_MARS_M / 1000.0) else ("CAPTURED" if gh_e_disp < 1.0 else "ESCAPED")
        fleet_sats = []
        n_cap_now = 0
        for fs in tr.get("fleet_trajs", []):
            pk = fs["pos_km"][k_end]
            ek = float(fs["e_hist"][k_end])
            hpk = float(fs["hp_hist_km"][k_end])
            thk = float(fs["throttle_hist"][k_end])
            st_str = "CAPTURED" if ek < 1.0 else ("BURNING" if thk > 0.5 else "APPROACH")
            if ek < 1.0:
                n_cap_now += 1
            st_tr = max(1, (k_end + 1) // 48)
            tr_pts = fs["pos_km"][: k_end + 1 : st_tr]
            fleet_sats.append({
                "sat_id": fs["sat_id"],
                "name": fs["name"],
                "plane": fs["plane"],
                "x_km": round(float(pk[0]), 1),
                "y_km": round(float(pk[1]), 1),
                "z_km": round(float(pk[2]), 1),
                "e": round(ek, 3),
                "hp_km": round(hpk, 1),
                "status": st_str,
                "bt_km": fs["bt_km"],
                "br_km": fs["br_km"],
                "tx": np.round(tr_pts[:, 0], 1).tolist(),
                "ty": np.round(tr_pts[:, 1], 1).tolist(),
                "tz": np.round(tr_pts[:, 2], 1).tolist(),
            })
        mars_moi = {
            "e_now": round(float(true_el["e"]), 4),
            "e_est": round(float(est_el["e"]), 4),
            "hp_km": round(float(true_el["hp_km"]), 1),
            "ha_km": round(float(true_el["ha_km"]), 1) if math.isfinite(true_el["ha_km"]) else None,
            "alt_km": round(float(true_el["alt_km"]), 1),
            "v_km_s": round(float(true_el["v_km_s"]), 3),
            "captured": bool(true_el["e"] < 1.0),
            "burning": burning_now,
            "eclipse_blackout": eclipse_en,
            "in_eclipse_window": in_ecl_win,
            "star_tracker_active": bool(not eclipse_en or not in_ecl_win),
            "light_time_min": tr["transfer_summary"]["light_time_min"],
            "tof_days": tr["transfer_summary"]["tof_days"],
            "c3_km2_s2": tr["transfer_summary"]["c3_km2_s2"],
            "mars_radius_km": round(float(R_MARS_M / 1000.0), 1),
            "bplane": tr["bplane"],
            "ghost_e": round(gh_e_disp, 3),
            "ghost_hp_km": round(float(gh_el["hp_km"]), 1),
            "ghost_outcome": gh_outcome,
            "fleet_captured_count": n_cap_now,
            "fleet_total": len(fleet_sats),
            "fleet_sats": fleet_sats,
            "aerobraking": tr.get("aerobraking"),
        }

    # 3D Chase / First-Person Seeker POV vehicle rig & sensor ray geometry
    v_nrm = max(speed_hud_mps, 1e-3)
    v_dir = (v_true_end / v_nrm).tolist()
    gnc_tlm = state.gnc_plant.telemetry() if (gnc_active and state.gnc_plant is not None) else None
    if gnc_tlm is not None:
        pov_thr_pct = float(gnc_tlm.get("throttle_pct", 0.0))
        pov_gim_deg = float(gnc_tlm.get("tvc_gimbal_deg", 0.0))
        pov_fin_deg = float(gnc_tlm.get("fin_defl_deg", 0.0))
    elif sc == "booster_rtls":
        pov_thr_pct = 82.0 if (10.0 <= t_cur <= 45.0 or t_cur >= 255.0) else (45.0 if 105.0 <= t_cur <= 150.0 else 0.0)
        pov_gim_deg = 4.5 if pov_thr_pct > 0 else 0.0
        pov_fin_deg = 14.0 if (150.0 < t_cur < 275.0) else 0.0
    elif sc == "lunar_lander":
        pov_thr_pct = 62.0 if agl_m_now > 5.0 else 18.0
        pov_gim_deg = 2.8
        pov_fin_deg = 0.0
    elif sc == "mars_moi_fleet":
        pov_thr_pct = 100.0 * float(tr["throttle_hist"][k_end])
        pov_gim_deg = 1.6 * math.sin(0.07 * t_cur) if pov_thr_pct > 5.0 else 0.0
        pov_fin_deg = 0.0
    else:
        pov_thr_pct = 0.0
        pov_gim_deg = 0.0
        pov_fin_deg = 0.0

    pad_z_disp = float(pad_ref[2]) / 1000.0 if sc in ("booster_rtls", "lunar_lander", "hypersonic_hgv", "mars_moi_fleet") else float(pad_ref[2])
    lidar_rays: list[dict[str, Any]] | None = None
    if sc == "lunar_lander" and lunar_hda is not None and lunar_hda.get("dark_lidar_on", True):
        cone_rad = 15.0 * DEG2RAD
        lidar_rays = []
        for bi in range(3):
            az_b = bi * (2.0 * math.pi / 3.0)
            u_b = np.array([
                math.sin(cone_rad) * math.cos(az_b),
                math.sin(cone_rad) * math.sin(az_b),
                -math.cos(cone_rad),
            ], dtype=np.float64)
            d_w = R_true_end @ u_b
            # Ray-plane intersection with Shackleton rim floor (pad_ref[2]) capped at 2.5 km slant
            if d_w[2] < -0.08:
                s_hit = max(0.0, float(p_true_end[2] - pad_ref[2])) / (-float(d_w[2]))
                inc_deg = math.degrees(math.acos(min(1.0, abs(float(d_w[2])))))
                valid = bool(s_hit <= 2500.0 and inc_deg <= 45.0)
                s_draw = min(s_hit, 2500.0)
            else:
                s_draw = 1200.0
                inc_deg = 85.0
                valid = False
            hit_w = p_true_end + s_draw * d_w
            lidar_rays.append({
                "hit_x": round(float(hit_w[0]) / scale, 4),
                "hit_y": round(float(hit_w[1]) / scale, 4),
                "hit_z": round(float(hit_w[2]) / 1000.0, 3),
                "valid": valid,
                "inc_deg": round(inc_deg, 1),
                "range_m": round(s_draw, 1),
            })

    f_spec_b = state.gnc_plant.f_b if (gnc_active and state.gnc_plant is not None) else f_true_chunk[-1]
    f_norm = max(float(np.linalg.norm(f_spec_b)), 1e-3)
    force_vec_b = (np.asarray(f_spec_b, dtype=np.float64) / f_norm).tolist()
    grav_vec_b = (R_true_end.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).tolist()
    flex_notch_live = bool(cfg.get("flex_notch", True))
    if booster_ellipse is not None:
        flex_amp_deg = float(booster_ellipse.get("flex_rate_rms_dps", 0.5)) * (0.28 if flex_notch_live else 1.45)
    else:
        flex_amp_deg = (0.35 if flex_notch_live else 1.2) * (1.0 + 0.6 * max(0.0, g_load_hud - 1.0))

    pov_state = {
        "R_true": [[round(float(x), 4) for x in row] for row in R_true_end],
        "R_est": [[round(float(x), 4) for x in row] for row in last_nav["R"]],
        "R_ghost": [[round(float(x), 4) for x in row] for row in state.ghost_R],
        "v_dir": [round(float(x), 4) for x in v_dir],
        "force_vec_b": [round(float(x), 4) for x in force_vec_b],
        "gravity_vec_b": [round(float(x), 4) for x in grav_vec_b],
        "flex_amp_deg": round(float(flex_amp_deg), 3),
        "flex_phase_rad": round(float((t_cur * 11.3) % (2.0 * math.pi)), 3),
        "flex_notch_on": flex_notch_live,
        "pad_xyz": [round(float(pad_ref[0]) / scale, 4), round(float(pad_ref[1]) / scale, 4), round(pad_z_disp, 3)],
        "agl_m": round(agl_m_now, 1),
        "vz_mps": round(vz_hud_mps, 2),
        "speed_mps": round(speed_hud_mps, 1),
        "g_load": round(g_load_hud, 2),
        "throttle_pct": round(pov_thr_pct, 1),
        "gimbal_deg": round(pov_gim_deg, 2),
        "gimbal_vec_deg": gnc_tlm.get("gimbal_vec_deg", [0.0, 0.0]) if gnc_tlm is not None else [0.0, 0.0],
        "gimbal_xy_deg": gnc_tlm.get("gimbal_xy_deg", [0.0, 0.0]) if gnc_tlm is not None else [0.0, 0.0],
        "fin_defl_deg": round(pov_fin_deg, 1),
        "wind_vec_w": gnc_tlm.get("wind_vec_w", [0.0, 0.0, 0.0]) if gnc_tlm is not None else [0.0, 0.0, 0.0],
        "wind_local_mps": gnc_tlm.get("wind_local_mps", 0.0) if gnc_tlm is not None else 0.0,
        "wind_mps": gnc_tlm.get("wind_now_mps", 0.0) if gnc_tlm is not None else 0.0,
        "wind_gust_mps": gnc_tlm.get("wind_gust_mps", float(cfg.get("gnc_wind_mps", 0.0))) if gnc_tlm is not None else float(cfg.get("gnc_wind_mps", 0.0)),
        "thrust_delta_pct": gnc_tlm.get("thrust_delta_pct", float(cfg.get("gnc_thrust_pct", 0.0))) if gnc_tlm is not None else float(cfg.get("gnc_thrust_pct", 0.0)),
        "isp_delta_pct": gnc_tlm.get("isp_delta_pct", float(cfg.get("gnc_isp_pct", 0.0))) if gnc_tlm is not None else float(cfg.get("gnc_isp_pct", 0.0)),
        "r5f_nav_coupled": bool(gnc_tlm.get("r5f_nav_coupled", False)) if gnc_tlm is not None else False,
        "r5f_hil_loop": bool(gnc_tlm.get("r5f_hil_loop", False)) if gnc_tlm is not None else False,
        "sig3_h_m": round(sig3_h_now, 2),
        "sig3_v_m": round(float(3.0 * float(last_nav["p_std"][2])), 2),
        "lidar_rays": lidar_rays,
    }

    frame_ms = (time.perf_counter() - t0) * 1000.0
    ftrt_x = chunk_dt_s / max(frame_ms / 1000.0, 1e-6)
    hw_ftrt_x = chunk_dt_s / max(hw_ms / 1000.0, 1e-6)
    return {
        "seq": state.seq,
        "reset_gen": state.reset_gen,
        "faults": {
            "thermal_rem_s": round(state.thermal_shock_rem_s, 1),
            "thermal_cycle_active": bool(state.thermal_cycle_active),
            "thermal_cycle_pct": thermal_cycle_pct,
            "vib_rem_s": round(state.vib_burst_rem_s, 1),
            "jam_rem_s": round(state.gnss_jam_rem_s, 1),
        },
        "guided_demo": state._snapshot_guided_demo_locked(),
        "pl_regs": pl_regs_now,
        "t_s": round(t_cur, 2),
        "duration_s": round(float(tr["t"][-1]), 1),
        "progress_pct": round(100.0 * state.idx / max(n_total, 1), 1),
        "frame_ms": round(frame_ms, 1),
        "hw_ms": round(hw_ms, 1),
        "ftrt_x": round(ftrt_x, 2),
        "hw_ftrt_x": round(hw_ftrt_x, 2),
        "hw_max_ftrt_x": round(hw_max_ftrt_x, 2),
        "fs_hil_hz": state._fs_hil_hz,
        "continuous_silicon": bool((not state.mock) and (not fast_fwd)),
        "mode_label": (
            "MOCK (Calibrated 3-Axis DRG Model)"
            if state.mock
            else f"LIVE ZUBoard 1CG ({state.host}:{state.port} · {state.pl_clk_hz/1e6:.0f} MHz Triad · {state._fs_hil_hz/1e3:.0f} kHz / {hw_max_ftrt_x:.1f}x RT)"
        ),
        "hw_version": f"0x{state.hw_version:08X}",
        "status_hex": status_hex,
        "cfg": cfg,
        "scenario_meta": SCENARIO_META[sc],
        "tier_label": f"Custom ({base_short} · {gp['bias_dph']:.1f} dph)" if gp.get("is_custom") else TIER_LABELS[cfg["tier"]],
        "active_sensor_label": active_sensor_label,
        "active_track_label": active_track_label,
        "baseline_label": baseline_label,
        "hw_regs": hw_regs,
        "filter_label": FILTER_LABELS[cfg["filter_mode"]],
        "plan": {
            "x": tr["plan_x"],
            "y": tr["plan_y"],
            "z": tr.get("plan_z"),
            "z_unit": tr.get("plan_z_unit", "m MSL"),
            "unit": tr["plan_unit"],
            "coast_x": tr.get("coast_x"),
            "coast_y": tr.get("coast_y"),
            "has_geo": tr.get("geo_anchor") is not None,
            "lat": tr.get("plan_lat"),
            "lon": tr.get("plan_lon"),
            "center_lat": tr.get("center_lat"),
            "center_lon": tr.get("center_lon"),
            "map_zoom": tr.get("map_zoom"),
        },
        "kpi": {
            "pos_err_m": round(pos_err_m, 2),
            "ghost_err_m": round(ghost_err_m, 2),
            "sig3_m": round(3.0 * p_std_3d, 2),
            "hdg_err_deg": round(hdg_err_deg, 2),
            "att_err_deg": round(att_err_deg, 2),
            "ghost_att_deg": round(ghost_att_deg, 2),
            "rate_rms_dps": round(rate_rms_dps, 4),
            "clq_peak": round(clq_peak, 4),
            "slew_hold": slew_hold_any,
            "temp_c": round(state.thermal_temp_c, 1),
            "pll_df_hz": round(pll_df_hz, 2),
            "tcn_mdph": round(tcn_mdph, 1),
            "gnss_denied": in_denied_now,
            "dvl_in_range": bool(tr["dvl_valid"][k_end]) if "dvl_valid" in tr else False,
            "dvl_locked": (bool(tr["dvl_valid"][k_end]) and not bool(cfg.get("dvl_hold_off", False))) if "dvl_valid" in tr else False,
            "trn_in_range": bool(tr["dvl_valid"][k_end]) if (sc == "lunar_lander" and "dvl_valid" in tr) else False,
            "trn_locked": (bool(tr["dvl_valid"][k_end]) and not bool(cfg.get("trn_hold_off", False))) if (sc == "lunar_lander" and "dvl_valid" in tr) else False,
            "seafloor_hab_m": round(float(tr["seafloor_hab_m"][k_end]), 1) if "seafloor_hab_m" in tr else None,
            "vib_active": vib_active,
            "q_mult": round(float(last_nav["q_mult"]), 2),
            "r_mult": round(float(last_nav["r_mult"]), 2),
            "q_acc_mult": round(float(last_nav.get("q_acc_mult", last_nav["q_mult"])), 2),
            "q_gyr_mult": round(float(last_nav.get("q_gyr_mult", last_nav["q_mult"])), 2),
            "r_nhc_mult": round(float(last_nav.get("r_nhc_mult", last_nav["r_mult"])), 2),
            "r_grav_mult": round(float(last_nav.get("r_grav_mult", last_nav["r_mult"])), 2),
            "ai_p_zupt": round(float(last_nav.get("p_zupt", 0.0)), 3),
            "ai_adapter_model": str(last_nav.get("ai_model", "CausalAIIMUAdapterNet")),
            "nees_3d": round(float(last_nav["nees_3d"]), 2),
            "r5f_eskf_us": state.r5f_last_mb["eskf_us"],
            "r5f_ai_us": state.r5f_last_mb["ai_us"],
            "r5f_wcet_us": state.r5f_last_mb["wcet_us"],
            "r5f_p_zupt": state.r5f_last_mb["p_zupt"],
            "r5f_steps": state.r5f_last_mb["steps"],
            "r5f_ai_evals": state.r5f_last_mb["ai_evals"],
            "roll_deg": round(roll_hud_deg, 1),
            "pitch_deg": round(pitch_hud_deg, 1),
            "heading_deg": round(hdg_hud_deg, 1),
            "est_roll_deg": round(est_roll_deg, 1),
            "est_pitch_deg": round(est_pitch_deg, 1),
            "est_heading_deg": round(est_hdg_deg, 1),
            "ghost_roll_deg": round(ghost_roll_deg, 1),
            "ghost_pitch_deg": round(ghost_pitch_deg, 1),
            "ghost_att_err_deg": round(ghost_att_deg, 2),
            "inverted": inverted_hud,
            "g_load": round(g_load_hud, 2),
            "speed_mps": round(speed_hud_mps, 1),
            "vz_mps": round(vz_hud_mps, 2),
            "agl_m": round(agl_m_now, 1),
            "alt_display": round(t_alt_3d, 2),
            "alt_unit": tr.get("plan_z_unit", "m MSL"),
        },
        "hist_track": list(state.hist_track),
        "hist_err": list(state.hist_err),
        "hist_pl": list(state.hist_pl),
        "hist_ft": list(state.hist_ft),
        "pov_state": pov_state,
        "startracker": star_payload,
        "lunar_ellipse": lunar_ellipse,
        "lunar_hda": lunar_hda,
        "booster_ellipse": booster_ellipse,
        "hgv_telemetry": hgv_telemetry,
        "mars_moi": mars_moi,
        "tetrad_fdi": state._last_tetrad_status,
        "r5f_fc": state._r5f_fc_summary,
        "gnc": gnc_tlm,
        "celestial": state._last_celestial,
        "ftrt_job": state.get_ftrt_status(include_results=False),
    }
