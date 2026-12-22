"""IMU HOOTL gyro tier presets, ADEV loaders, mock triad, and 15-state ESKF."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from host.generate_hil_imu_csvs import G0, R_EARTH, TIERS
from host.hootl.ai_imu_adapter import MODEL_SPEC as AI_IMU_MODEL_SPEC, TrainedAIIMUCovarianceAdapter
from host.hootl.scenarios import G_MOON, MU_EARTH, _REPO_ROOT, _rotvec_to_mat, _skew
from host.mars_moi_fleet import mars_gravity_accel
from model.mems_gyro_model import DEG2RAD, PRESETS, RAD2DEG

TIER_LABELS = {
    "stage1_v4_selfcal": "Self-Calibrating Tactical Gyro (~0.08 °/hr)",
    "tactical_uncal_130": "Uncalibrated Tactical Gyro (130 °/hr + g-sens)",
    "consumer_mems": "Consumer MEMS Gyro (450 °/hr + RRW)",
}

TIER_SHORT_LABELS = {
    "stage1_v4_selfcal": "Self-Calibrating Tactical Gyro",
    "tactical_uncal_130": "Uncalibrated Tactical Gyro",
    "consumer_mems": "Consumer MEMS Gyro",
}

FILTER_LABELS = {
    "r5f_eskf_ai": "Live R5F SO(3) ESKF + INT8 AI-IMU (IPC)",
    "eskf_ai": "Adaptive AI-IMU ESKF (15-State SO(3))",
    "eskf_fixed": "Fixed-Cov ESKF (15-State SO(3))",
    "strapdown": "Pure Open-Loop Strapdown INS",
}

FILTER_SHORT_LABELS = {
    "r5f_eskf_ai": "R5F AI-ESKF",
    "eskf_ai": "AI-ESKF",
    "eskf_fixed": "Fixed ESKF",
    "strapdown": "Strapdown",
}

BASELINE_MODES = {
    "consumer_openloop": "Baseline: Consumer MEMS (Open-Loop)",
    "active_openloop": "Baseline: Active Sensor (Open-Loop)",
    "off": "Baseline: Hidden",
}

# Calibrated physical gyro performance presets matching live ZUBoard 1CG silicon measurements
PRESET_GYRO_PARAMS: dict[str, dict[str, Any]] = {
    "stage1_v4_selfcal": {
        "bias_dph": 0.08,
        "arw_deg_rt_hr": 0.0342,
        "bi_dph": 0.0335,
        "rrw_deg_hr32": 0.162,
        "sy_setpoint_pct": 0.0,
        "g_sens_hz_per_g": 0.05,
        "is_custom": False,
    },
    "tactical_uncal_130": {
        "bias_dph": 132.0,
        "arw_deg_rt_hr": 0.216,
        "bi_dph": 3.40,
        "rrw_deg_hr32": 259.2,
        "sy_setpoint_pct": 0.15,
        "g_sens_hz_per_g": 0.05,
        "is_custom": False,
    },
    "consumer_mems": {
        "bias_dph": 450.0,
        "arw_deg_rt_hr": 2.30,
        "bi_dph": 56.6,
        "rrw_deg_hr32": 2592.0,
        "sy_setpoint_pct": 0.25,
        "g_sens_hz_per_g": 0.08,
        "is_custom": False,
    },
}


def _preset_gyro_params(tier_key: str) -> dict[str, Any]:
    base = PRESET_GYRO_PARAMS.get(tier_key, PRESET_GYRO_PARAMS["stage1_v4_selfcal"])
    return dict(base)


def _build_effective_tier_cfg(tier_key: str, gyro_params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build effective hardware + model tier dictionary from base tier and user gyro knobs.

    Returns ``(eff_tier_cfg, hw_regs_preview)`` where ``eff_tier_cfg`` drives both live
    ZUBoard 1CG PL AXI-Lite registers and ``StreamingMockTriad`` / ``StreamingNavFilter``.
    """
    base = dict(TIERS[tier_key])
    ref = PRESET_GYRO_PARAMS[tier_key]

    bias_dph = float(np.clip(gyro_params.get("bias_dph", ref["bias_dph"]), 0.0, 1000.0))
    arw_deg_rt_hr = float(np.clip(gyro_params.get("arw_deg_rt_hr", ref["arw_deg_rt_hr"]), 0.005, 5.0))
    bi_dph = float(np.clip(gyro_params.get("bi_dph", ref["bi_dph"]), 0.01, 200.0))
    rrw_deg_hr32 = float(np.clip(gyro_params.get("rrw_deg_hr32", ref["rrw_deg_hr32"]), 0.05, 3000.0))
    sy_pct = float(np.clip(gyro_params.get("sy_setpoint_pct", ref["sy_setpoint_pct"]), 0.0, 0.50))

    # Preserve realistic 3-axis bias sign/ratio diversity from the base tier
    b_base = np.array(base["bias_dph"], dtype=np.float64)
    b_scale = bias_dph / max(abs(float(b_base[0])), 1e-6)
    bias_axes = [round(float(x * b_scale), 4) for x in b_base]

    # Map ARW (deg/rt-hr) linearly onto PL REG_NOISE_AMP & mock arw_dps_sqrt_hz
    arw_ratio = arw_deg_rt_hr / max(float(ref["arw_deg_rt_hr"]), 1e-6)
    adc_noise = int(np.clip(round(base["adc_noise"] * arw_ratio), 0, 65535))
    force_noise = int(np.clip(round(base["force_noise"] * arw_ratio), 0, 65535))
    arw_dps_sqrt_hz = float(base["arw_dps_sqrt_hz"]) * arw_ratio

    # Map RRW (deg/hr^1.5) linearly onto PL REG_RRW_STEP & mock rrw_dps_sqrt_s
    rrw_ratio = rrw_deg_hr32 / max(float(ref["rrw_deg_hr32"]), 1e-6)
    rrw_step = int(np.clip(round(base["rrw_step"] * rrw_ratio), 0, 65535))
    rrw_dps_sqrt_s = float(base["rrw_dps_sqrt_s"]) * rrw_ratio

    # Map SY_SETPOINT (%) directly onto PL REG_SY_SETPOINT (0xA0)
    sy_frac = sy_pct / 100.0
    sy_reg = int(round(sy_frac * (1 << 22))) & 0xFFFFFF
    noise_amp_reg = ((adc_noise & 0xFFFF) << 16) | (force_noise & 0xFFFF)

    eff = dict(base)
    eff["bias_dph"] = bias_axes
    eff["adc_noise"] = adc_noise
    eff["force_noise"] = force_noise
    eff["rrw_step"] = rrw_step
    eff["sy_setpoint_frac"] = sy_frac
    eff["arw_dps_sqrt_hz"] = arw_dps_sqrt_hz
    eff["rrw_dps_sqrt_s"] = rrw_dps_sqrt_s
    eff["bi_dph"] = bi_dph

    hw_regs = {
        "bias_dph_axes": [round(x, 2) for x in bias_axes],
        "reg_noise_amp_hex": f"0x{noise_amp_reg:08X}",
        "adc_noise": adc_noise,
        "force_noise": force_noise,
        "reg_rrw_step": rrw_step,
        "reg_sy_setpoint_hex": f"0x{sy_reg:06X}",
        "sy_setpoint_pct": round(sy_pct, 3),
    }
    return eff, hw_regs


def _load_saved_adev_presets() -> dict[str, Any]:
    """Load saved live-silicon IEEE Std 952 ADEV curves for all 3 sensor tier presets."""
    studies = _REPO_ROOT / "studies"
    missions_path = studies / "hil_imu_missions_data.json"
    bt4h_path = studies / "hil_datasets" / "stage1_4hr_bathtub_box13_live.json"

    presets_out: dict[str, Any] = {}
    missions_tiers: dict[str, Any] = {}
    if missions_path.exists():
        try:
            missions_tiers = json.loads(missions_path.read_text(encoding="utf-8")).get("gyro_specs", {}).get("tiers", {})
        except Exception:
            missions_tiers = {}

    bt4h_data: dict[str, Any] | None = None
    if bt4h_path.exists():
        try:
            bt4h_data = json.loads(bt4h_path.read_text(encoding="utf-8"))
        except Exception:
            bt4h_data = None

    # Common dense log-tau grid (0.01 s -> 4,800 s) for smooth real-time knob adjustment
    tau_grid = np.geomspace(0.01, 4800.0, 48)

    def _ieee_curve(taus: np.ndarray, n_arw: float, b_bi: float, k_rrw: float) -> np.ndarray:
        return np.sqrt((60.0 * n_arw) ** 2 / taus + b_bi**2 + (k_rrw**2) * taus / 10800.0)

    for tk in ("stage1_v4_selfcal", "tactical_uncal_130", "consumer_mems"):
        defaults = _preset_gyro_params(tk)
        src_label = "IEEE Std 952 Model"
        raw_taus: list[float] = []
        raw_dph: list[float] = []

        if tk == "stage1_v4_selfcal" and bt4h_data is not None:
            raw_taus = [float(x) for x in bt4h_data.get("taus_s", [])]
            raw_dph = [float(x) for x in bt4h_data.get("adev_rms_ftr_dph", [])]
            src_label = "Saved 4-Hr Live Silicon (100 Hz Boxcar N=8192)"
        elif tk in missions_tiers:
            mt = missions_tiers[tk]
            soak_t = [float(x) for x in mt.get("live_soak_taus", [])]
            soak_y = [float(x) for x in mt.get("live_soak_dph", [])]
            fit_t = [float(x) for x in mt.get("fit_taus", [])]
            fit_y = [float(x) for x in mt.get("fit_dph", [])]
            if soak_t and soak_y:
                raw_taus, raw_dph = soak_t, soak_y
                src_label = "Saved 600 s Live Silicon + IEEE 952 Fit"
            elif fit_t and fit_y:
                raw_taus, raw_dph = fit_t, fit_y
                src_label = "Saved IEEE 952 Fit"

        if len(raw_taus) >= 4:
            # Interpolate in log-log onto tau_grid inside measured range; extrapolate outside via IEEE 952
            rt = np.asarray(raw_taus, dtype=np.float64)
            ry = np.maximum(np.asarray(raw_dph, dtype=np.float64), 1e-4)
            model_y = _ieee_curve(tau_grid, defaults["arw_deg_rt_hr"], defaults["bi_dph"], defaults["rrw_deg_hr32"])
            interp_y = np.exp(np.interp(np.log(tau_grid), np.log(rt), np.log(ry)))
            # Smoothly use measured curve inside [rt[0], rt[-1]] and scale IEEE model continuously outside
            lo_ratio = float(ry[0] / _ieee_curve(np.array([rt[0]]), defaults["arw_deg_rt_hr"], defaults["bi_dph"], defaults["rrw_deg_hr32"])[0])
            hi_ratio = float(ry[-1] / _ieee_curve(np.array([rt[-1]]), defaults["arw_deg_rt_hr"], defaults["bi_dph"], defaults["rrw_deg_hr32"])[0])
            saved_dph = np.where(
                tau_grid < rt[0],
                model_y * lo_ratio,
                np.where(tau_grid > rt[-1], model_y * hi_ratio, interp_y),
            )
        else:
            saved_dph = _ieee_curve(tau_grid, defaults["arw_deg_rt_hr"], defaults["bi_dph"], defaults["rrw_deg_hr32"])

        presets_out[tk] = {
            "key": tk,
            "label": TIER_SHORT_LABELS[tk],
            "source": src_label,
            "defaults": defaults,
            "taus_s": [round(float(x), 4) for x in tau_grid],
            "saved_dph": [round(float(x), 5) for x in saved_dph],
            "raw_live_taus": [round(float(x), 4) for x in raw_taus],
            "raw_live_dph": [round(float(x), 5) for x in raw_dph],
        }
    return {"presets": presets_out}

# Representative Pleiades (M45) star catalog in detector pixel coordinates (64x64 patch)

def _attitude_err_deg(R_est: np.ndarray, R_true: np.ndarray) -> float:
    frob = float(np.linalg.norm(R_est - R_true))
    return float(2.0 * math.asin(min(1.0, max(0.0, frob / (2.0 * math.sqrt(2.0))))) * RAD2DEG)


def _yaw_err_deg(R_est: np.ndarray, R_true: np.ndarray) -> float:
    psi_e = math.atan2(float(R_est[1, 0]), float(R_est[0, 0]))
    psi_t = math.atan2(float(R_true[1, 0]), float(R_true[0, 0]))
    d = (psi_e - psi_t + math.pi) % (2.0 * math.pi) - math.pi
    return float(d * RAD2DEG)


def _batch_expm_4x4(M: np.ndarray) -> np.ndarray:
    """Vectorized Padé(6,6) scaling-and-squaring matrix exponential for shape (..., 4, 4)."""
    norm = np.max(np.sum(np.abs(M), axis=-1), axis=-1)
    s = np.maximum(0, np.ceil(np.log2(np.maximum(norm, 1e-12)) + 1.0)).astype(np.int64)
    s_max = int(np.max(s))
    A = M / float(1 << s_max)
    I4 = np.broadcast_to(np.eye(4, dtype=np.float64), A.shape)
    A2 = A @ A
    A4 = A2 @ A2
    A6 = A4 @ A2
    U = A @ (0.5 * I4 + (1.0 / 66.0) * A2 + (1.0 / 15840.0) * A4)
    V = I4 + (5.0 / 44.0) * A2 + (1.0 / 792.0) * A4 + (1.0 / 665280.0) * A6
    E = np.linalg.solve(V - U, V + U)
    for _ in range(s_max):
        E = E @ E
    return E


# ---------------------------------------------------------------------------
# Stateful Streaming DRG Mock (Matches Live 3-Axis PL Physics & Register Map)
# ---------------------------------------------------------------------------
class StreamingMockTriad:
    """Stateful 3-axis slow-envelope DRG resonator + closed-loop FTR/CLQ/PLL model.

    Mirrors the live XCZU1CG 3-Axis Lockstep Triad register behavior:
      - Tier bias, ARW, RRW random walk, SY_SETPOINT g-sensitivity (2*dW(g)*SY)
      - Thermal TCF frequency shift (-0.33 Hz/C) + causal analog phase lag
        cancelled by hardware DRIVE_PHI_FREQCO (0xB4) when tempco_en=True
      - Thermal hysteresis residual bias cancelled when tcn_en=True
      - Schmitt CLQ slew-freeze (CTRL[11]) + feedforward bandwidth extension
    """

    def __init__(self) -> None:
        self.p = PRESETS["drg_11khz_q100k"]
        self.rng = np.random.default_rng(0x5A550104)
        self.sx = np.zeros(3, dtype=np.float64)
        self.sy = np.zeros(3, dtype=np.float64)
        self.sx_prev = np.zeros(3, dtype=np.float64)
        self.ftr_int = np.zeros(3, dtype=np.float64)
        self.clq_int = np.zeros(3, dtype=np.float64)
        self.rrw_dps = np.zeros(3, dtype=np.float64)
        self.bi_flicker_dps = np.zeros(3, dtype=np.float64)
        self.hyst_state = 0.0
        self.last_temp_c = 25.0
        self.sim_time_s = 0.0
        self.reset(TIERS["stage1_v4_selfcal"], np.zeros(3))

    def reset(self, tier_cfg: dict[str, Any], w0_dps: np.ndarray) -> None:
        ag = self.p.angular_gain
        gamma_y = self.p.w0 / self.p.q_y
        k_xy = 2.0 * ag * (self.p.quad_equiv_dps * DEG2RAD)
        sy_sp = float(tier_cfg["sy_setpoint_frac"])
        self.sx[:] = 0.0
        self.sy[:] = sy_sp
        self.sx_prev[:] = 0.0
        bias_dps = np.array(tier_cfg["bias_dph"], dtype=np.float64) / 3600.0
        self.ftr_int[:] = 2.0 * ag * (w0_dps + bias_dps) * DEG2RAD
        self.clq_int[:] = -k_xy + gamma_y * sy_sp
        self.rrw_dps[:] = 0.0
        self.bi_flicker_dps[:] = 0.0
        self.hyst_state = 0.0
        self.last_temp_c = 25.0
        self.sim_time_s = 0.0

    def step_chunk(
        self,
        w_cmd_dps: np.ndarray,
        f_norm_g: np.ndarray,
        fs_hz: float,
        tier_cfg: dict[str, Any],
        temp_c: float,
        tempco_en: bool,
        slew_freeze_en: bool,
        tcn_en: bool,
        notch_2f0_en: bool = True,
        boxcar_log2: int = 13,
    ) -> dict[str, np.ndarray]:
        n = len(w_cmd_dps)
        T = 1.0 / fs_hz
        ag = self.p.angular_gain
        gamma_y = self.p.w0 / self.p.q_y
        k_xy = 2.0 * ag * (self.p.quad_equiv_dps * DEG2RAD)
        kp_ftr, ki_ftr = 240.0, 12_000.0
        kp_clq, ki_clq = 240.0, 12_000.0

        bias_dps = np.array(tier_cfg["bias_dph"], dtype=np.float64) / 3600.0
        sy_sp = float(tier_cfg["sy_setpoint_frac"])
        g_sens = float(tier_cfg["g_sens_hz_per_g"])
        sx_thresh = 1200.0 / float(1 << 22)
        # Model wideband noise folding at 100 Hz when hardware pre-decimation boxcar is disabled
        box_fold = 1.0 if boxcar_log2 >= 13 else (1.8 if boxcar_log2 >= 11 else (3.5 if boxcar_log2 >= 9 else 6.1))
        arw_std = float(tier_cfg["arw_dps_sqrt_hz"]) * math.sqrt(fs_hz) * box_fold
        rrw_T_std = float(tier_cfg["rrw_dps_sqrt_s"]) * math.sqrt(T)
        # Exact discrete Ornstein-Uhlenbeck step over sample period T (tau_corr = 25 s)
        bi_dps = float(tier_cfg.get("bi_dph", 0.0)) / 3600.0
        bi_alpha_T = math.exp(-T / 25.0)
        bi_T_std = bi_dps * math.sqrt(max(1.0 - bi_alpha_T * bi_alpha_T, 0.0))

        df_t_hz = self.p.df_per_c_hz * (temp_c - 25.0)
        # Hardware DRIVE_PHI_TEMPCO cancels 0.020 deg/Hz phase leakage into quad (~0.41 dps over 30 C)
        k_deg_per_hz = 0.020
        phi_leak_dps = 0.0 if tempco_en else (-120.0 * math.sin(k_deg_per_hz * df_t_hz * DEG2RAD))
        # Thermal hysteresis bias (lagged dT/dt state) cancelled ~96% by causal TCN
        dT = temp_c - self.last_temp_c
        self.last_temp_c = temp_c
        self.hyst_state = 0.94 * self.hyst_state + 0.06 * (temp_c - 25.0) + 0.15 * dT
        # ~3.6 dph/C raw thermal hysteresis -> 108 dph at +30 C (matches R5F tcn_mdph ~118,750!)
        tcn_true_hyst_dps = (3.8 * self.hyst_state) / 3600.0
        tcn_est_dps = tcn_true_hyst_dps * 0.965 if tcn_en else 0.0
        hyst_resid_dps = tcn_true_hyst_dps - tcn_est_dps

        # Pre-draw per-sample stochastic increments in a single vectorized RNG pass
        rrw_inc = self.rng.normal(0.0, rrw_T_std, size=(n, 3)) if rrw_T_std > 0.0 else np.zeros((n, 3), dtype=np.float64)
        bi_inc = self.rng.normal(0.0, bi_T_std, size=(n, 3)) if bi_T_std > 0.0 else np.zeros((n, 3), dtype=np.float64)
        arw_draw = self.rng.normal(0.0, arw_std, size=(n, 3)) if arw_std > 0.0 else np.zeros((n, 3), dtype=np.float64)

        # Precompute exact 4x4 continuous-time transition & integral operators across all n samples:
        #   z = [sx, sy, ftr_int, clq_int]^T, dz/dt = A z + b
        #   z(T) = E z(0) + Phi1 b,  z_bar = (Phi1 z(0) + Phi2 b) / T
        # Runs in O(n) (~0.05-0.15 ms) instead of O(n * sub) Python loops (~14-45 ms)!
        dw_arr = 2.0 * math.pi * ((f_norm_g - 1.0) * g_sens)
        A = np.zeros((n, 4, 4), dtype=np.float64)
        A[:, 0, 0] = -0.5 * (gamma_y + kp_ftr)
        A[:, 0, 1] = dw_arr
        A[:, 0, 2] = -0.5
        A[:, 1, 0] = -dw_arr
        A[:, 1, 1] = -0.5 * (gamma_y + kp_clq)
        A[:, 1, 3] = 0.5
        A[:, 2, 0] = ki_ftr
        A[:, 3, 1] = -ki_clq
        I4 = np.eye(4, dtype=np.float64)
        E_all = _batch_expm_4x4(A * T)
        Phi1_all = np.linalg.solve(A, E_all - I4)
        Phi2_all = np.linalg.solve(A, Phi1_all - T * I4)

        w_out = np.zeros((n, 3), dtype=np.float64)
        clq_out = np.zeros((n, 3), dtype=np.float64)
        sx_out = np.zeros((n, 3), dtype=np.float64)
        hold_out = np.zeros(n, dtype=int)
        pll_hz_out = np.full(n, df_t_hz, dtype=np.float64)

        b_const_1 = 0.5 * (k_xy + kp_clq * sy_sp)
        b_const_3 = ki_clq * sy_sp
        Z = np.vstack([self.sx, self.sy, self.ftr_int, self.clq_int])  # shape (4, 3)
        B = np.zeros((4, 3), dtype=np.float64)
        B[1, :] = b_const_1
        B[3, :] = b_const_3

        # Precompute slew-freeze fallback substep count (only triggered on rare high-rate shocks)
        sub_slew = max(10, min(80, int(round(400.0 / fs_hz)))) if slew_freeze_en else 1
        dt_slew = T / sub_slew

        for i in range(n):
            # Advance RRW & BI with exact midpoint average over [0, T]
            rrw_prev = self.rrw_dps.copy()
            self.rrw_dps += rrw_inc[i]
            if bi_T_std > 0.0:
                bi_prev = self.bi_flicker_dps.copy()
                self.bi_flicker_dps = bi_alpha_T * self.bi_flicker_dps + bi_inc[i]
                bi_mid = 0.5 * (bi_prev + self.bi_flicker_dps)
            else:
                bi_mid = self.bi_flicker_dps
            omega_eff = (
                w_cmd_dps[i] + bias_dps + 0.5 * (rrw_prev + self.rrw_dps) + bi_mid + phi_leak_dps + hyst_resid_dps
            ) * DEG2RAD

            B[0, :] = ag * omega_eff
            Z_next = E_all[i] @ Z + Phi1_all[i] @ B
            Z_bar = (Phi1_all[i] @ Z + Phi2_all[i] @ B) * fs_hz

            # Check whether nonlinear Schmitt CLQ slew-freeze threshold was crossed during this step
            hold_i = 0
            if slew_freeze_en and (
                np.any(np.abs(Z[0]) > sx_thresh)
                or np.any(np.abs(Z_next[0]) > sx_thresh)
                or np.any(np.abs(Z_bar[0]) > 0.45 * sx_thresh)
                or np.any(np.abs(2.0 * ag * omega_eff - Z[2]) > 0.03)
            ):
                dw_g = float(dw_arr[i])
                sx_s = Z[0].copy()
                sy_s = Z[1].copy()
                fi_s = Z[2].copy()
                ci_s = Z[3].copy()
                ftr_acc = np.zeros(3, dtype=np.float64)
                sx_acc = np.zeros(3, dtype=np.float64)
                clq_acc = np.zeros(3, dtype=np.float64)
                for _ in range(sub_slew):
                    fi_s += ki_ftr * sx_s * dt_slew
                    u_ftr = kp_ftr * sx_s + fi_s
                    in_hold = np.abs(sx_s) > sx_thresh
                    if np.any(in_hold):
                        hold_i = 1
                    e_sy = sy_sp - sy_s
                    ci_s += np.where(in_hold, 0.0, ki_clq * e_sy * dt_slew)
                    u_clq = kp_clq * e_sy + ci_s
                    dsx = 0.5 * (2.0 * ag * omega_eff - u_ftr - gamma_y * sx_s + 2.0 * dw_g * sy_s)
                    dsy = 0.5 * (k_xy + u_clq - gamma_y * sy_s - 2.0 * dw_g * sx_s)
                    sx_s += dsx * dt_slew
                    sy_s += dsy * dt_slew
                    ftr_acc += u_ftr
                    sx_acc += sx_s
                    clq_acc += u_clq
                Z[0], Z[1], Z[2], Z[3] = sx_s, sy_s, fi_s, ci_s
                ftr_avg = ftr_acc / sub_slew
                sx_avg = sx_acc / sub_slew
                clq_avg = clq_acc / sub_slew
            else:
                Z = Z_next
                sx_avg = Z_bar[0]
                sy_avg = Z_bar[1]
                ftr_avg = kp_ftr * sx_avg + Z_bar[2]
                clq_avg = kp_clq * (sy_sp - sy_avg) + Z_bar[3]

            dsx_dt = (sx_avg - self.sx_prev) * fs_hz
            self.sx_prev = sx_avg.copy()
            if slew_freeze_en:
                omega_dec = (ftr_avg + gamma_y * sx_avg + 2.0 * dsx_dt) / (2.0 * ag) / DEG2RAD
            else:
                omega_dec = (ftr_avg / (2.0 * ag)) / DEG2RAD
            alias_2f0_dps = 0.0 if notch_2f0_en else ((-9.82 / 3600.0) * math.cos(2.0 * math.pi * 0.000293 * self.sim_time_s))
            self.sim_time_s += T
            w_out[i] = omega_dec + alias_2f0_dps + arw_draw[i]
            clq_out[i] = clq_avg
            sx_out[i] = sx_avg
            hold_out[i] = hold_i

        self.sx[:] = Z[0]
        self.sy[:] = Z[1]
        self.ftr_int[:] = Z[2]
        self.clq_int[:] = Z[3]

        return {
            "w_dps": w_out,
            "clq": clq_out,
            "sx": sx_out,
            "hold": hold_out,
            "pll_hz": pll_hz_out,
            "tcn_mdph": float(tcn_est_dps * 3600.0 * 1000.0),
        }


# ---------------------------------------------------------------------------
# Live Streaming 15-State SO(3) Navigation Estimator (Strapdown / ESKF / AI-ESKF)
# ---------------------------------------------------------------------------
class StreamingNavFilter:
    """Real-time 15-state SO(3) ESKF supporting Strapdown, Fixed ESKF, and AI-IMU Adaptive ESKF."""

    def __init__(self, scenario: str, p0: np.ndarray, v0: np.ndarray, R0: np.ndarray, tier_key: str) -> None:
        self.scenario = scenario
        self.spherical = scenario in ("bqm", "t38", "flight737", "satellite")
        self.orbital = scenario == "satellite"
        self.hypersonic = scenario == "hypersonic_hgv"
        self.lunar = scenario == "lunar_lander"
        self.mars = scenario == "mars_moi_fleet"
        self.p = p0.astype(np.float64).copy()
        self.v = v0.astype(np.float64).copy()
        self.R = R0.astype(np.float64).copy()
        self.ba = np.zeros(3, dtype=np.float64)
        self.bg = np.zeros(3, dtype=np.float64)
        self.step_count = 0
        self.last_q_mult = 1.0
        self.last_r_mult = 1.0
        self.last_q_acc_mult = 1.0
        self.last_q_gyr_mult = 1.0
        self.last_r_nhc_mult = 1.0
        self.last_r_grav_mult = 1.0
        self.last_p_zupt = 0.0
        self.last_nees = 3.0
        head_stride = 5 if scenario in ("walk", "startracker") else 1
        self.ai_adapter = TrainedAIIMUCovarianceAdapter(head_stride=head_stride)
        self.rng_trn = np.random.default_rng(19690720)
        self._init_cov(tier_key)

    def _init_cov(self, tier_key: str) -> None:
        bg_std = {"stage1_v4_selfcal": 3e-5, "tactical_uncal_130": 6e-4, "consumer_mems": 2.5e-3}[tier_key]
        ba_std = {"stage1_v4_selfcal": 0.002, "tactical_uncal_130": 0.015, "consumer_mems": 0.04}[tier_key]
        self.P = np.diag(
            [0.2**2] * 3
            + [0.15**2] * 3
            + [0.005**2] * 3
            + [ba_std**2] * 3
            + [bg_std**2] * 3
        ).astype(np.float64)

    def _grav_up(self, pos: np.ndarray) -> np.ndarray:
        if self.mars:
            return -mars_gravity_accel(pos, include_j2=True)
        if self.lunar:
            return np.array([0.0, 0.0, G_MOON], dtype=np.float64)
        if self.hypersonic:
            # Altitude-varying spherical-Earth gravity matching build_hypersonic_hgv_truth (Edwards alt 702 m)
            h_msl = max(0.0, float(pos[2]) + 702.0)
            g_h = G0 * (6371000.0 / (6371000.0 + h_msl)) ** 2
            return np.array([0.0, 0.0, g_h], dtype=np.float64)
        if not self.spherical:
            return np.array([0.0, 0.0, G0], dtype=np.float64)
        center = np.array([0.0, 0.0, -R_EARTH], dtype=np.float64)
        r = pos - center
        rn = max(float(np.linalg.norm(r)), 1.0)
        if self.orbital:
            return (MU_EARTH / (rn * rn)) * (r / rn)
        return G0 * (r / rn)

    def _eskf_update(self, y_res: np.ndarray, H: np.ndarray, R_cov: np.ndarray) -> None:
        S = H @ self.P @ H.T + R_cov
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y_res
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = self.R @ _rotvec_to_mat(dx[6:9])
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def step(
        self,
        dt: float,
        w_meas_rads: np.ndarray,
        f_meas_mps2: np.ndarray,
        filter_mode: str,
        tier_cfg: dict[str, Any],
        gnss_pos: np.ndarray | None,
        v_odo_mps: float | np.ndarray | None,
        alt_baro_m: float | None,
        zupt_hint: bool,
        p_true: np.ndarray,
        star_R_meas: np.ndarray | None = None,
        star_sig_rad: np.ndarray | None = None,
    ) -> dict[str, Any]:
        self.step_count += 1

        wm = w_meas_rads - (np.zeros(3) if filter_mode == "strapdown" else self.bg)
        fm = f_meas_mps2 - (np.zeros(3) if filter_mode == "strapdown" else self.ba)

        dR = _rotvec_to_mat(wm * dt)
        R_next = self.R @ dR
        f_w_mid = 0.5 * (self.R @ fm + R_next @ fm)
        # 2-stage midpoint gravity integration (exact for orbital/Mars/hypersonic trajectories!)
        g_start = self._grav_up(self.p)
        a0 = f_w_mid - g_start
        p_mid = self.p + 0.5 * self.v * dt + 0.125 * a0 * (dt * dt)
        g_mid = self._grav_up(p_mid)
        a_w = f_w_mid - g_mid
        v_next = self.v + a_w * dt
        p_next = self.p + 0.5 * (self.v + v_next) * dt
        self.p, self.v, self.R = p_next, v_next, R_next

        # Trained strictly-causal AI-IMU 1D-CNN covariance adapter (pure-NumPy mirror of R5F CausalAIIMUAdapterNet)
        q_acc_mult = 1.0
        q_gyr_mult = 1.0
        r_nhc_mult = 1.0
        r_grav_mult = 1.0
        p_zupt = 1.0 if zupt_hint else 0.0
        if filter_mode == "eskf_ai":
            g_ref = 0.0 if (self.orbital or self.mars) else (G_MOON if self.lunar else G0)
            ai_out = self.ai_adapter.step_dt(f_meas_mps2, w_meas_rads, dt=dt, g_ref=g_ref)
            q_acc_mult = float(ai_out["q_acc_mult"])
            q_gyr_mult = float(ai_out["q_gyr_mult"])
            r_nhc_mult = float(ai_out["r_nhc_mult"])
            r_grav_mult = float(ai_out["r_grav_mult"])
            p_zupt = float(ai_out["p_zupt"])
        q_mult = 0.5 * (q_acc_mult + q_gyr_mult)
        r_mult = r_nhc_mult
        self.last_q_mult = q_mult
        self.last_r_mult = r_mult
        self.last_q_acc_mult = q_acc_mult
        self.last_q_gyr_mult = q_gyr_mult
        self.last_r_nhc_mult = r_nhc_mult
        self.last_r_grav_mult = r_grav_mult
        self.last_p_zupt = p_zupt

        if filter_mode != "strapdown":
            sig_a = max(float(tier_cfg["accel_noise_mps2"]), 0.005) * q_acc_mult
            sig_g = max(float(tier_cfg["arw_dps_sqrt_hz"]) * DEG2RAD * 3.0, 5e-5) * q_gyr_mult
            F = np.eye(15)
            F[0:3, 3:6] = np.eye(3) * dt
            F[3:6, 6:9] = -self.R @ _skew(fm) * dt
            F[3:6, 9:12] = -self.R * dt
            F[6:9, 6:9] = dR.T
            F[6:9, 12:15] = -np.eye(3) * dt

            Q = np.zeros((15, 15))
            Q[3:6, 3:6] = np.eye(3) * (sig_a**2) * dt
            Q[6:9, 6:9] = np.eye(3) * (sig_g**2) * dt
            Q[9:12, 9:12] = np.eye(3) * (2e-5**2) * dt
            Q[12:15, 12:15] = np.eye(3) * (max(float(tier_cfg["rrw_dps_sqrt_s"]) * DEG2RAD, 1e-7) ** 2) * dt
            self.P = F @ self.P @ F.T + Q

            # 1) GNSS position update (when not jammed / outside tunnel)
            if gnss_pos is not None and (self.step_count % 5 == 0):
                H_g = np.zeros((3, 15))
                H_g[:, 0:3] = np.eye(3)
                R_g = np.eye(3) * (0.45**2)
                self._eskf_update(gnss_pos - self.p, H_g, R_g)

            # 2) Scenario-specific aiding (matching R5F imu_nav_runner.c covariance scaling)
            r_baro = min(r_grav_mult, 12.0)
            if self.scenario == "walk":
                if (zupt_hint and filter_mode == "eskf_fixed") or (filter_mode == "eskf_ai" and (zupt_hint or p_zupt >= 0.55)):
                    sig_z = min(0.25, 0.02 * r_grav_mult)
                    H_z = np.zeros((3, 15))
                    H_z[:, 3:6] = np.eye(3)
                    R_z = np.eye(3) * (sig_z**2)
                    self._eskf_update(-self.v, H_z, R_z)
            elif self.scenario in ("auto", "pikes_peak", "stelvio", "monaco_gp", "sf_ggb") and (self.step_count % 2 == 0):
                odo_stopped = (v_odo_mps is None) or (abs(float(v_odo_mps)) < 0.35)
                if zupt_hint or (filter_mode == "eskf_ai" and self.scenario == "auto" and p_zupt >= 0.55 and odo_stopped):
                    sig_z = min(0.25, 0.025 * r_grav_mult)
                    H_z = np.zeros((3, 15))
                    H_z[:, 3:6] = np.eye(3)
                    R_z = np.eye(3) * (sig_z**2)
                    self._eskf_update(-self.v, H_z, R_z)
                elif v_odo_mps is not None:
                    v_b_hat = self.R.T @ self.v
                    H_n = np.zeros((3, 15))
                    H_n[:, 3:6] = self.R.T
                    H_n[:, 6:9] = _skew(v_b_hat)
                    # Match R5F imu_nav_runner.c: forward wheel odometer stays tight (0.12 m/s);
                    # r_nhc_mult relaxes lateral/vertical non-holonomic constraints during slip/shock.
                    R_n = np.diag([0.12**2, (0.25 * r_nhc_mult) ** 2, (0.15 * r_nhc_mult) ** 2])
                    self._eskf_update(np.array([v_odo_mps, 0.0, 0.0]) - v_b_hat, H_n, R_n)
                if self.scenario in ("pikes_peak", "stelvio", "sf_ggb") and alt_baro_m is not None:
                    H_alt = np.zeros((1, 15))
                    H_alt[0, 2] = 1.0
                    R_alt = np.array([[(1.8 * r_baro) ** 2]])
                    self._eskf_update(np.array([alt_baro_m - self.p[2]]), H_alt, R_alt)
            elif self.scenario in ("wingsuit", "booster_rtls", "lunar_lander") and (self.step_count % 2 == 0):
                if alt_baro_m is not None:
                    H_alt = np.zeros((1, 15))
                    H_alt[0, 2] = 1.0
                    alt_sig = 0.45 if self.scenario == "lunar_lander" else (3.0 if self.scenario == "booster_rtls" else 1.5)
                    R_alt = np.array([[(alt_sig * r_baro) ** 2]])
                    self._eskf_update(np.array([alt_baro_m - self.p[2]]), H_alt, R_alt)
                if self.scenario == "wingsuit" and v_odo_mps is not None:
                    v_b_hat = self.R.T @ self.v
                    v_obs = np.asarray(v_odo_mps, dtype=np.float64) if isinstance(v_odo_mps, np.ndarray) else np.array([float(v_odo_mps), 0.0, 0.0])
                    H_n = np.zeros((3, 15))
                    H_n[:, 3:6] = self.R.T
                    H_n[:, 6:9] = _skew(v_b_hat)
                    # Wind-corrupted airspeed + generous AoA/sideslip variance (no unrealistically tight ground NHC)
                    R_n = np.diag([(3.5 * r_nhc_mult) ** 2, (7.5 * r_nhc_mult) ** 2, (6.5 * r_nhc_mult) ** 2])
                    self._eskf_update(v_obs - v_b_hat, H_n, R_n)
                elif self.scenario == "lunar_lander" and v_odo_mps is not None and p_true is not None:
                    # Optical Terrain-Relative Navigation (TRN) 2D crater-rim landmark fix (below 6 km)
                    sig_trn = 3.2 * r_nhc_mult
                    z_xy = p_true[:2] + self.rng_trn.normal(0.0, 3.2, 2)
                    H_trn = np.zeros((2, 15))
                    H_trn[0, 0] = 1.0
                    H_trn[1, 1] = 1.0
                    R_trn = np.diag([sig_trn**2, sig_trn**2])
                    self._eskf_update(z_xy - self.p[:2], H_trn, R_trn)
            elif self.scenario == "submarine" and (self.step_count % 2 == 0):
                # Pressure depth sensor (always available underwater) + DVL bottom-lock when seafloor < 220 m below hull
                if alt_baro_m is not None:
                    H_dep = np.zeros((1, 15))
                    H_dep[0, 2] = 1.0
                    R_dep = np.array([[(0.45 * r_baro) ** 2]])
                    self._eskf_update(np.array([alt_baro_m - self.p[2]]), H_dep, R_dep)
                if v_odo_mps is not None:
                    # True 4-beam Janus DVL measures full 3-axis body velocity bottom-track [vx, vy, vz]
                    v_b_hat = self.R.T @ self.v
                    v_dvl = np.asarray(v_odo_mps, dtype=np.float64) if isinstance(v_odo_mps, np.ndarray) else np.array([float(v_odo_mps), 0.0, 0.0])
                    H_dvl = np.zeros((3, 15))
                    H_dvl[:, 3:6] = self.R.T
                    H_dvl[:, 6:9] = _skew(v_b_hat)
                    R_dvl = np.diag([(0.10 * r_nhc_mult) ** 2, (0.14 * r_nhc_mult) ** 2, (0.12 * r_nhc_mult) ** 2])
                    self._eskf_update(v_dvl - v_b_hat, H_dvl, R_dvl)
            elif self.scenario in ("bqm", "t38", "flight737", "satellite") and (self.step_count % 2 == 0):
                if alt_baro_m is not None:
                    center = np.array([0.0, 0.0, -R_EARTH])
                    r_vec = self.p - center
                    r_norm = max(float(np.linalg.norm(r_vec)), 1.0)
                    alt_est = r_norm - R_EARTH
                    r_hat = r_vec / r_norm
                    H_alt = np.zeros((1, 15))
                    H_alt[0, 0:3] = r_hat
                    alt_sig = 12.0 if self.orbital else 1.8
                    R_alt = np.array([[(alt_sig * r_baro) ** 2]])
                    self._eskf_update(np.array([alt_baro_m - alt_est]), H_alt, R_alt)
                if v_odo_mps is not None and not self.orbital:
                    # Realistic pitot-static airspeed (corrupted by winds aloft + high-G angle-of-attack/sideslip)
                    v_b_hat = self.R.T @ self.v
                    v_tas = np.asarray(v_odo_mps, dtype=np.float64) if isinstance(v_odo_mps, np.ndarray) else np.array([float(v_odo_mps), 0.0, 0.0])
                    H_n = np.zeros((3, 15))
                    H_n[:, 3:6] = self.R.T
                    H_n[:, 6:9] = _skew(v_b_hat)
                    R_n = np.diag([(4.5 * r_nhc_mult) ** 2, (9.0 * r_nhc_mult) ** 2, (7.5 * r_nhc_mult) ** 2])
                    self._eskf_update(v_tas - v_b_hat, H_n, R_n)

            # 3) Tightly-coupled Celestial Star-Tracker attitude quaternion update (Goldeye G-034 SWIR)
            if star_R_meas is not None and star_sig_rad is not None:
                y_att = Rotation.from_matrix(self.R.T @ star_R_meas).as_rotvec()
                H_att = np.zeros((3, 15))
                H_att[:, 6:9] = np.eye(3)
                R_att = np.diag((star_sig_rad * max(1.0, 0.35 * r_nhc_mult)) ** 2)
                self._eskf_update(y_att, H_att, R_att)

            # 3D position NEES
            e_p = self.p - p_true
            try:
                self.last_nees = float(e_p @ np.linalg.inv(self.P[:3, :3] + np.eye(3) * 1e-6) @ e_p)
            except np.linalg.LinAlgError:
                self.last_nees = 3.0
        else:
            # Pure strapdown still keeps baro vertical damping on BQM so altitude doesn't go to infinity
            if self.scenario == "bqm" and alt_baro_m is not None:
                center = np.array([0.0, 0.0, -R_EARTH])
                r_vec = self.p - center
                r_norm = max(float(np.linalg.norm(r_vec)), 1.0)
                r_hat = r_vec / r_norm
                alt_err = alt_baro_m - (r_norm - R_EARTH)
                self.p += 0.04 * alt_err * r_hat
                self.v += 0.01 * alt_err * r_hat
            self.last_nees = 0.0

        p_std = np.sqrt(np.maximum(np.diag(self.P[:3, :3]), 0.0))
        return {
            "p": self.p.copy(),
            "v": self.v.copy(),
            "R": self.R.copy(),
            "p_std": p_std,
            "q_mult": q_mult,
            "r_mult": r_mult,
            "q_acc_mult": q_acc_mult,
            "q_gyr_mult": q_gyr_mult,
            "r_nhc_mult": r_nhc_mult,
            "r_grav_mult": r_grav_mult,
            "p_zupt": p_zupt,
            "ai_model": AI_IMU_MODEL_SPEC["name"] if filter_mode == "eskf_ai" else "fixed",
            "nees_3d": self.last_nees,
        }


