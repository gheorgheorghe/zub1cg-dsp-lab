"""Closed-Loop 6-DOF Powered-Descent GNC & Thrust-Vector Control (TVC) Flight Computer.

Closes the real feedback loop around the live ZUBoard 1CG 3-Axis MEMS Triad and 15-state ESKF:
  1. True 6-DOF rigid-body plant (position, velocity, SO(3) attitude, angular rate, propellant mass)
     evolves under real gimbaled main-engine thrust + RCS attitude torques + gravity (1.622 m/s^2 Moon
     or 9.80665 m/s^2 Earth).
  2. Live ZUBoard 1CG silicon measures the plant's TRUE angular rates (with real PL bias, ARW,
     thermal drift, and g-sensitivity) and feeds the 15-state ESKF estimator.
  3. The GNC autopilot computes throttle and TVC gimbal commands PURELY from the ESTIMATED state
     (p_hat, v_hat, R_hat, w_hat) — never ground truth!

Result:
  - Under Self-Calibrating Tactical Gyro + Optical TRN/GNSS, the vehicle flies straight onto the
    Shackleton Rim or LZ-1 pad and sticks a pinpoint vertical touchdown (<3 m miss, <2 deg tilt).
  - Under Consumer MEMS, uncompensated thermal shock, or Crater Shadow drift, attitude/position
    estimation error corrupts the TVC vector so the TRUE rocket physically pitches over and crashes
    off-pad in 3D!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

G0 = 9.80665
G_MOON = 1.622
RAD2DEG = 180.0 / math.pi
DEG2RAD = math.pi / 180.0


def _rotvec_to_mat(rv: np.ndarray) -> np.ndarray:
    x, y, z = float(rv[0]), float(rv[1]), float(rv[2])
    ang2 = x * x + y * y + z * z
    if ang2 < 1e-24:
        return np.eye(3, dtype=np.float64)
    ang = math.sqrt(ang2)
    inv_a = 1.0 / ang
    kx, ky, kz = x * inv_a, y * inv_a, z * inv_a
    c = math.cos(ang)
    s = math.sin(ang)
    omc = 1.0 - c
    return np.array(
        [
            [c + kx * kx * omc, kx * ky * omc - kz * s, kx * kz * omc + ky * s],
            [ky * kx * omc + kz * s, c + ky * ky * omc, ky * kz * omc - kx * s],
            [kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc],
        ],
        dtype=np.float64,
    )


def _rot_err_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    tr = (
        float(R_a[0, 0] * R_b[0, 0] + R_a[1, 0] * R_b[1, 0] + R_a[2, 0] * R_b[2, 0])
        + float(R_a[0, 1] * R_b[0, 1] + R_a[1, 1] * R_b[1, 1] + R_a[2, 1] * R_b[2, 1])
        + float(R_a[0, 2] * R_b[0, 2] + R_a[1, 2] * R_b[1, 2] + R_a[2, 2] * R_b[2, 2])
    )
    cos_ang = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.acos(cos_ang) * RAD2DEG


def _vee_so3(M: np.ndarray) -> np.ndarray:
    return np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]], dtype=np.float64) * 0.5


def _align_z_axis(R_ref: np.ndarray, z_des: np.ndarray) -> np.ndarray:
    """Build target SO(3) rotation whose body +Z axis aligns with unit vector z_des, minimizing yaw twist."""
    zn = z_des / max(float(np.linalg.norm(z_des)), 1e-9)
    x_hint = R_ref[:, 0]
    x_proj = x_hint - float(np.dot(x_hint, zn)) * zn
    if float(np.linalg.norm(x_proj)) < 1e-5:
        x_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_proj = x_hint - float(np.dot(x_hint, zn)) * zn
        if float(np.linalg.norm(x_proj)) < 1e-5:
            x_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_proj = x_hint - float(np.dot(x_hint, zn)) * zn
    xn = x_proj / max(float(np.linalg.norm(x_proj)), 1e-9)
    yn = np.cross(zn, xn)
    yn /= max(float(np.linalg.norm(yn)), 1e-9)
    return np.column_stack([xn, yn, zn])


class ClosedLoopGNCPlant:
    """6-DOF rigid-body rocket/lander plant controlled exclusively by estimated nav state."""

    def __init__(self, scenario: str, truth: dict[str, Any], k0: int = 0) -> None:
        self.scenario = scenario
        self.is_lunar = scenario == "lunar_lander"
        self.g_mag = G_MOON if self.is_lunar else G0
        self.g_up = np.array([0.0, 0.0, self.g_mag], dtype=np.float64)

        self.pad_pos = truth["pos_w"][-1].astype(np.float64).copy()
        self.pad_z = float(self.pad_pos[2])

        # Vehicle inertia / actuator limits
        if self.is_lunar:
            self.mass_dry = 4200.0
            self.mass_prop0 = 3600.0
            self.isp_s = 325.0
            self.t_max_mps2 = 8.5      # ~5.2 lunar-g max thrust-to-weight
            self.t_min_mps2 = 0.35
            self.max_gimbal_deg = 12.0
            self.kp_pos = 0.045
            self.kv_vel = 0.42
            self.kr_att = 4.2
            self.kw_rate = 3.2
            self.max_tilt_land_deg = 10.0
            self.max_v_land_mps = 3.8
            self.max_pad_miss_m = 25.0
        else:
            # Reusable Orbital Booster RTLS (LZ-1 Hover-Slam)
            self.mass_dry = 25000.0
            self.mass_prop0 = 22000.0
            self.isp_s = 288.0
            self.t_max_mps2 = 36.0     # ~3.67 g_E peak landing/entry burn
            self.t_min_mps2 = 1.5
            self.max_gimbal_deg = 14.0
            self.kp_pos = 0.065
            self.kv_vel = 0.52
            self.kr_att = 5.0
            self.kw_rate = 3.6
            self.max_tilt_land_deg = 8.0
            self.max_v_land_mps = 4.5
            self.max_pad_miss_m = 30.0

        self.reset_from_truth(truth, k0)

    def reset_from_truth(self, truth: dict[str, Any], k0: int = 0) -> None:
        n = len(truth["t"])
        k = max(0, min(int(k0), n - 1))
        self.p = truth["pos_w"][k].astype(np.float64).copy()
        self.v = truth["vel_w"][k].astype(np.float64).copy()
        self.R = truth["R_wb"][k].astype(np.float64).copy()
        self.w = truth["w_b"][k].astype(np.float64).copy()
        self.f_b = truth["f_b"][k].astype(np.float64).copy()
        frac_rem = max(0.16, 1.0 - 0.84 * (float(k) / max(float(n - 1), 1.0)))
        self.mass_prop = self.mass_prop0 * frac_rem

        self.terminated = False
        self.outcome = "GUIDED DESCENT"
        self.tvc_gimbal_deg = 0.0
        self.throttle_pct = 0.0
        self.tilt_true_deg = 0.0
        self.pad_miss_m = float(math.hypot(self.p[0] - self.pad_pos[0], self.p[1] - self.pad_pos[1]))
        self.agl_m = max(0.0, float(self.p[2] - self.pad_z))
        self.impact_speed_mps = 0.0
        self.impact_tilt_deg = 0.0
        self.max_tilt_deg = 0.0
        self.est_att_err_deg = 0.0
        self.wind_gust_mps = 0.0
        self.wind_az_deg = 215.0
        self.thrust_delta_pct = 0.0
        self.isp_delta_pct = 0.0
        self.wind_vec_w = np.zeros(3, dtype=np.float64)
        self.gimbal_vec_deg = (0.0, 0.0)
        self.fin_defl_deg = 0.0
        self.r5f_nav_coupled = False
        self.prop_depleted = False

    def set_live_perturbations(
        self,
        wind_gust_mps: float = 0.0,
        wind_az_deg: float = 215.0,
        thrust_delta_pct: float = 0.0,
        isp_delta_pct: float = 0.0,
        r5f_nav_coupled: bool = False,
    ) -> None:
        """Update live wind-gust shear and thrust/Isp perturbations in-flight without resetting vehicle pose."""
        self.wind_gust_mps = float(np.clip(float(wind_gust_mps), 0.0, 60.0))
        self.wind_az_deg = float(wind_az_deg) % 360.0
        self.thrust_delta_pct = float(np.clip(float(thrust_delta_pct), -25.0, 25.0))
        self.isp_delta_pct = float(np.clip(float(isp_delta_pct), -25.0, 25.0))
        self.r5f_nav_coupled = bool(r5f_nav_coupled)

    def snapshot(self) -> dict[str, Any]:
        return {
            "p": self.p.copy(),
            "v": self.v.copy(),
            "R": self.R.copy(),
            "w": self.w.copy(),
            "f_b": self.f_b.copy(),
            "mass_prop": float(self.mass_prop),
            "terminated": bool(self.terminated),
            "outcome": str(self.outcome),
            "tvc_gimbal_deg": float(self.tvc_gimbal_deg),
            "throttle_pct": float(self.throttle_pct),
            "tilt_true_deg": float(self.tilt_true_deg),
            "pad_miss_m": float(self.pad_miss_m),
            "agl_m": float(self.agl_m),
            "impact_speed_mps": float(self.impact_speed_mps),
            "impact_tilt_deg": float(self.impact_tilt_deg),
            "max_tilt_deg": float(self.max_tilt_deg),
            "est_att_err_deg": float(self.est_att_err_deg),
            "wind_vec_w": self.wind_vec_w.copy(),
            "gimbal_vec_deg": tuple(self.gimbal_vec_deg),
            "fin_defl_deg": float(self.fin_defl_deg),
            "prop_depleted": bool(self.prop_depleted),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.p = snap["p"].copy()
        self.v = snap["v"].copy()
        self.R = snap["R"].copy()
        self.w = snap["w"].copy()
        self.f_b = snap["f_b"].copy()
        self.mass_prop = float(snap["mass_prop"])
        self.terminated = bool(snap["terminated"])
        self.outcome = str(snap["outcome"])
        self.tvc_gimbal_deg = float(snap["tvc_gimbal_deg"])
        self.throttle_pct = float(snap["throttle_pct"])
        self.tilt_true_deg = float(snap["tilt_true_deg"])
        self.pad_miss_m = float(snap["pad_miss_m"])
        self.agl_m = float(snap["agl_m"])
        self.impact_speed_mps = float(snap["impact_speed_mps"])
        self.impact_tilt_deg = float(snap["impact_tilt_deg"])
        self.max_tilt_deg = float(snap["max_tilt_deg"])
        self.est_att_err_deg = float(snap["est_att_err_deg"])
        if "wind_vec_w" in snap:
            self.wind_vec_w = snap["wind_vec_w"].copy()
        if "gimbal_vec_deg" in snap:
            self.gimbal_vec_deg = tuple(snap["gimbal_vec_deg"])
        if "fin_defl_deg" in snap:
            self.fin_defl_deg = float(snap["fin_defl_deg"])
        if "prop_depleted" in snap:
            self.prop_depleted = bool(snap["prop_depleted"])

    def step(
        self,
        dt: float,
        p_ref: np.ndarray,
        v_ref: np.ndarray,
        a_ref: np.ndarray,
        R_ref: np.ndarray,
        w_ref: np.ndarray,
        p_hat: np.ndarray,
        v_hat: np.ndarray,
        R_hat: np.ndarray,
        w_hat: np.ndarray,
        t_cur: float,
        t_end: float,
    ) -> dict[str, Any]:
        """Advance TRUE 6-DOF vehicle plant by dt using control derived ONLY from estimated state."""
        if self.terminated:
            self.w = np.zeros(3, dtype=np.float64)
            self.v = np.zeros(3, dtype=np.float64)
            self.f_b = self.R.T @ self.g_up
            self.throttle_pct = 0.0
            self.tvc_gimbal_deg = 0.0
            return self.telemetry()

        t_go = max(float(t_end - t_cur), 1.5)
        e_att_vec = Rotation.from_matrix(self.R.T @ R_hat).as_rotvec()
        self.est_att_err_deg = float(np.linalg.norm(e_att_vec) * RAD2DEG)

        # ------------------------------------------------------------------
        # 1. Closed-Loop Guidance Law (uses ONLY estimated state p_hat, v_hat)
        #    Blends nominal trajectory tracking with ZEM/ZEV terminal targeting.
        # ------------------------------------------------------------------
        e_p = p_ref - p_hat
        e_v = v_ref - v_hat
        # Soft clamp huge position error so guidance commands realistic finite corrective burns
        e_p_clamped = np.clip(e_p, -1500.0, 1500.0)
        e_v_clamped = np.clip(e_v, -120.0, 120.0)

        if t_go < 25.0:
            # Terminal ZEM/ZEV optimal powered-descent guidance toward pad_pos
            kp_t = min(0.18, 6.0 / max(t_go * t_go, 25.0))
            kv_t = min(0.85, 4.0 / max(t_go, 4.5))
            a_cmd_w = a_ref + kp_t * e_p_clamped + kv_t * e_v_clamped + self.g_up
        else:
            a_cmd_w = a_ref + self.kp_pos * e_p_clamped + self.kv_vel * e_v_clamped + self.g_up

        # Keep vertical thrust positive during active powered descent
        if self.is_lunar or t_cur > 155.0:
            a_cmd_w[2] = max(float(a_cmd_w[2]), 0.25 * self.g_mag)

        has_pert = (not self.is_lunar) and (
            abs(self.wind_gust_mps) > 1e-4
            or abs(self.thrust_delta_pct) > 1e-4
            or abs(self.isp_delta_pct) > 1e-4
        )
        agl_hat = max(0.0, float(p_hat[2] - self.pad_z))
        if has_pert and agl_hat < 120.0:
            # Terminal upright tip-over cone clamp matching bare-metal r5f_gnc_fc_step
            max_cone_deg = 2.5 + 15.5 * max(0.0, min(1.0, agl_hat / 120.0))
            a_h = float(math.hypot(a_cmd_w[0], a_cmd_w[1]))
            a_h_cap = float(a_cmd_w[2]) * math.tan(max_cone_deg * DEG2RAD)
            if a_h > a_h_cap and a_h_cap > 0.0:
                sc_cone = a_h_cap / a_h
                a_cmd_w[0] *= sc_cone
                a_cmd_w[1] *= sc_cone

        a_mag = float(np.linalg.norm(a_cmd_w))
        prop_reserve = 660.0 if (has_pert and (abs(self.thrust_delta_pct) > 1e-4 or abs(self.isp_delta_pct) > 1e-4)) else 0.0
        if (self.mass_prop - prop_reserve) <= 1.0:
            t_cmd = 0.0
            R_des = R_ref.copy()
            if has_pert and (self.p[2] - self.pad_z) > 2.0:
                self.prop_depleted = True
        else:
            t_cmd = float(np.clip(a_mag, self.t_min_mps2, self.t_max_mps2))
            if a_mag > 0.25:
                R_des = _align_z_axis(R_ref, a_cmd_w / a_mag)
            else:
                R_des = R_ref.copy()

        # ------------------------------------------------------------------
        # 2. Attitude & TVC Gimbal Controller (uses ONLY R_hat, w_hat!)
        # ------------------------------------------------------------------
        # Error between ESTIMATED attitude and desired thrust attitude:
        # If R_hat has drifted from R_true, the autopilot commands the WRONG torque & thrust vector!
        e_R_hat = _vee_so3(R_des.T @ R_hat)
        e_w_hat = w_hat - w_ref
        alpha_cmd = -self.kr_att * e_R_hat - self.kw_rate * e_w_hat
        max_alpha = 1.65 if self.is_lunar else 2.2
        alpha_cmd = np.clip(alpha_cmd, -max_alpha, max_alpha)

        # TVC gimbal deflection required to generate pitch/yaw torque
        gim_x_deg = float(np.clip(alpha_cmd[0] / max(max_alpha, 1e-6), -1.0, 1.0)) * self.max_gimbal_deg
        gim_y_deg = float(np.clip(alpha_cmd[1] / max(max_alpha, 1e-6), -1.0, 1.0)) * self.max_gimbal_deg
        self.gimbal_vec_deg = (gim_x_deg, gim_y_deg)
        gimbal_rad = float(np.clip(math.hypot(alpha_cmd[0], alpha_cmd[1]) / max(max_alpha, 1e-6), 0.0, 1.0)) * (
            self.max_gimbal_deg * DEG2RAD
        )
        self.tvc_gimbal_deg = float(gimbal_rad * RAD2DEG)
        self.throttle_pct = float(100.0 * t_cmd / max(self.t_max_mps2, 1e-6))

        # ------------------------------------------------------------------
        # 3. Integrate TRUE 6-DOF Rigid-Body Dynamics under Actual Thrust & R5F Wind Shear
        # ------------------------------------------------------------------
        w_next = np.clip(self.w + alpha_cmd * dt, -3.5, 3.5)
        w_mid = 0.5 * (self.w + w_next)
        R_mid = self.R @ _rotvec_to_mat(0.5 * w_mid * dt)
        R_next = self.R @ _rotvec_to_mat(w_mid * dt)

        if has_pert:
            thr_sc = max(0.70, min(1.30, 1.0 + self.thrust_delta_pct / 100.0))
            isp_sc = max(0.70, min(1.30, 1.0 + self.isp_delta_pct / 100.0))
            t_eff = min(t_cmd * thr_sc, self.t_max_mps2 * thr_sc)
            h_agl = max(0.0, float(self.p[2] - self.pad_z))
            delta_a_wind = np.zeros(3, dtype=np.float64)
            if abs(self.wind_gust_mps) > 1e-4:
                az_r = self.wind_az_deg * DEG2RAD
                wx0 = self.wind_gust_mps * math.cos(az_r)
                wy0 = self.wind_gust_mps * math.sin(az_r)
                s_hi = math.exp(-(h_agl - 20000.0) / 8000.0) if h_agl > 20000.0 else 1.0
                dh_jet = (h_agl - 8500.0) / 3800.0
                s_jet = 1.0 + 0.30 * math.exp(-dh_jet * dh_jet)
                s_surf = (0.78 + 0.22 * math.sqrt(h_agl / 120.0)) if h_agl < 120.0 else 1.0
                u_gust = max(0.0, min(1.0, (h_agl - 20.0) / 1400.0))
                s_veer = 0.70 * (4.0 * u_gust * (1.0 - u_gust))
                w_e = s_hi * s_surf * (s_jet * wx0 - s_veer * wy0)
                w_n = s_hi * s_surf * (s_jet * wy0 + s_veer * wx0)
                self.wind_vec_w = np.array([w_e, w_n, 0.0], dtype=np.float64)

                rho_h = 1.225 * math.exp(-min(h_agl, 90000.0) / 7200.0)
                m_tot_now = max(self.mass_dry + self.mass_prop, 1.0)
                u_body = R_mid[:, 2]

                def _aero_acc(v_vec: np.ndarray, with_crossflow: bool) -> np.ndarray:
                    spd_v = float(np.linalg.norm(v_vec))
                    if spd_v < 1e-4:
                        return np.zeros(3, dtype=np.float64)
                    qbar = 0.5 * rho_h * spd_v * spd_v
                    vh = v_vec / spd_v
                    retro = -vh
                    dot_ur = float(np.dot(u_body, retro))
                    sin2_rel = max(0.0, min(1.0, 1.0 - dot_ur * dot_ur))
                    cda_e = 32.0 * (1.0 + (4.8 * sin2_rel if with_crossflow else 0.0))
                    a_d = -(qbar * cda_e / m_tot_now) * vh
                    a_l = np.zeros(3, dtype=np.float64)
                    if qbar > 50.0 and spd_v > 5.0:
                        sa_vec = u_body - dot_ur * retro
                        sa = float(np.linalg.norm(sa_vec))
                        ax_gate = max(0.0, min(1.0, (dot_ur - 0.35) * 2.5)) if with_crossflow else 1.0
                        if sa > 1e-4 and ax_gate > 0.0:
                            sin_max = max(math.sin(18.0 * DEG2RAD), 1e-3)
                            cl_a = 18.0 / sin_max
                            l_cap = (qbar * 18.0) / m_tot_now
                            l_mag = ax_gate * min((qbar * cl_a * sa) / m_tot_now, l_cap)
                            a_l = sa_vec * (l_mag / sa)
                    return a_d + a_l

                delta_a_wind = _aero_acc(self.v - self.wind_vec_w, True) - _aero_acc(self.v, False)
            else:
                self.wind_vec_w[:] = 0.0

            f_thrust_b = np.array([0.0, 0.0, t_eff], dtype=np.float64)
            f_spec_w = 0.5 * (self.R @ f_thrust_b + R_next @ f_thrust_b) + delta_a_wind
            a_true_w = f_spec_w - self.g_up
            v_next = self.v + a_true_w * dt
            p_next = self.p + 0.5 * (self.v + v_next) * dt

            mass_tot = self.mass_dry + self.mass_prop
            mdot = (mass_tot * t_eff) / max(self.isp_s * isp_sc * G0, 1.0)
            self.mass_prop = max(prop_reserve, self.mass_prop - mdot * dt)
            self.f_b = R_mid.T @ f_spec_w
            self.fin_defl_deg = (
                float(min(20.0, math.hypot(e_R_hat[0], e_R_hat[1]) * RAD2DEG * 1.4))
                if (300.0 < h_agl < 28000.0)
                else 0.0
            )
        else:
            self.wind_vec_w[:] = 0.0
            # Specific force in body frame (thrust along body +Z + small TVC side force)
            f_thrust_b = np.array([0.0, 0.0, t_cmd], dtype=np.float64)
            a_true_w = 0.5 * (self.R @ f_thrust_b + R_next @ f_thrust_b) - self.g_up
            v_next = self.v + a_true_w * dt
            p_next = self.p + 0.5 * (self.v + v_next) * dt

            # Burn propellant proportional to thrust acceleration
            mass_tot = self.mass_dry + self.mass_prop
            mdot = (mass_tot * t_cmd) / max(self.isp_s * G0, 1.0)
            self.mass_prop = max(0.0, self.mass_prop - mdot * dt)
            self.f_b = f_thrust_b.copy()
            h_agl_nom = max(0.0, float(p_next[2] - self.pad_z))
            self.fin_defl_deg = 14.0 if ((not self.is_lunar) and 350.0 < h_agl_nom < 26000.0) else 0.0

        self.p = p_next
        self.v = v_next
        self.R = R_next
        self.w = w_next

        # Compute live metrics
        z_world_body = self.R[:, 2]
        self.tilt_true_deg = float(math.degrees(math.acos(float(np.clip(z_world_body[2], -1.0, 1.0)))))
        self.max_tilt_deg = max(self.max_tilt_deg, self.tilt_true_deg)
        self.pad_miss_m = float(math.hypot(self.p[0] - self.pad_pos[0], self.p[1] - self.pad_pos[1]))
        self.agl_m = float(self.p[2] - self.pad_z)

        # Check ground contact / tip-over termination
        spd = float(np.linalg.norm(self.v))
        if (self.agl_m <= 0.0 and t_cur > 10.0) or (t_cur >= t_end - 0.15):
            self.p[2] = max(self.p[2], self.pad_z)
            self.agl_m = max(0.0, float(self.p[2] - self.pad_z))
            self.impact_speed_mps = spd
            self.impact_tilt_deg = self.tilt_true_deg
            self.terminated = True
            if (
                self.pad_miss_m <= self.max_pad_miss_m
                and self.impact_speed_mps <= self.max_v_land_mps
                and self.impact_tilt_deg <= self.max_tilt_land_deg
            ):
                self.outcome = "PINPOINT TOUCHDOWN"
            elif self.impact_tilt_deg > 28.0:
                self.outcome = "TIP-OVER CRASH"
            elif self.pad_miss_m > 120.0:
                self.outcome = "OFF-PAD CRASH"
            elif self.impact_speed_mps > self.max_v_land_mps * 2.0:
                self.outcome = "HARD IMPACT CRASH"
            else:
                self.outcome = "HARD LANDING (MARGINAL)"
        elif self.tilt_true_deg > 88.0 and (self.is_lunar and t_cur > 155.0):
            self.impact_speed_mps = spd
            self.impact_tilt_deg = self.tilt_true_deg
            self.terminated = True
            self.outcome = "TIP-OVER LOSS OF CONTROL"
        else:
            if t_go < 25.0:
                self.outcome = "TERMINAL HOVER-SLAM" if not self.is_lunar else "TERMINAL RIM DESCENT"
            else:
                self.outcome = "GUIDED DESCENT"

        return self.telemetry()

    def flex_metrics(self) -> dict[str, float]:
        """Return empirical 100 Hz structural-bending notch rejection and TVC chatter metrics."""
        n = max(self._flex_samples, 1)
        in_rms = math.sqrt(self._flex_in_sq / n) * RAD2DEG
        filt_rms = math.sqrt(self._flex_filt_sq / n) * RAD2DEG
        rej_db = 20.0 * math.log10(max(filt_rms, 1e-9) / max(in_rms, 1e-9)) if in_rms > 1e-9 else 0.0
        chatter_rms = math.sqrt(self._flex_tvc_chatter_sq / n)
        return {
            "flex_in_rms_dps": round(in_rms, 3),
            "flex_filt_rms_dps": round(filt_rms, 3),
            "notch_rej_db": round(rej_db, 2),
            "tvc_chatter_rms_deg_s": round(chatter_rms, 2),
            "peak_flex_tvc_rate_deg_s": round(float(self.peak_flex_tvc_rate_deg_s), 2),
        }

    def telemetry(self) -> dict[str, Any]:
        return {
            "active": True,
            "terminated": bool(self.terminated),
            "outcome": str(self.outcome),
            "tvc_gimbal_deg": round(float(self.tvc_gimbal_deg), 2),
            "throttle_pct": round(float(self.throttle_pct), 1),
            "tilt_true_deg": round(float(self.tilt_true_deg), 2),
            "max_tilt_deg": round(float(self.max_tilt_deg), 2),
            "pad_miss_m": round(float(self.pad_miss_m), 2),
            "agl_m": round(max(0.0, float(self.agl_m)), 1),
            "speed_mps": round(float(np.linalg.norm(self.v)), 2),
            "impact_speed_mps": round(float(self.impact_speed_mps), 2),
            "impact_tilt_deg": round(float(self.impact_tilt_deg), 2),
            "est_att_err_deg": round(float(self.est_att_err_deg), 2),
            "fuel_pct": round(100.0 * self.mass_prop / max(self.mass_prop0, 1.0), 1),
            "fin_defl_deg": round(float(self.fin_defl_deg), 1),
            "gimbal_vec_deg": [round(float(self.gimbal_vec_deg[0]), 2), round(float(self.gimbal_vec_deg[1]), 2)],
            "gimbal_xy_deg": [round(float(self.gimbal_vec_deg[0]), 2), round(float(self.gimbal_vec_deg[1]), 2)],
            "wind_gust_mps": round(float(self.wind_gust_mps), 1),
            "wind_local_mps": round(float(math.hypot(self.wind_vec_w[0], self.wind_vec_w[1])), 1),
            "wind_now_mps": round(float(math.hypot(self.wind_vec_w[0], self.wind_vec_w[1])), 1),
            "wind_vec_w": [round(float(self.wind_vec_w[0]), 2), round(float(self.wind_vec_w[1]), 2), 0.0],
            "thrust_delta_pct": round(float(self.thrust_delta_pct), 1),
            "isp_delta_pct": round(float(self.isp_delta_pct), 1),
            "r5f_nav_coupled": bool(self.r5f_nav_coupled),
            "r5f_hil_loop": bool(self.r5f_nav_coupled),
            "prop_depleted": bool(self.prop_depleted),
        }


# ---------------------------------------------------------------------------
# Design 4: Two-Stage Aero-Gridfin + Terminal TVC Hover-Slam Blending
#           + Post-Blackout Innovation-Clamped Re-Acquisition Filter
# ---------------------------------------------------------------------------
R_WGS84_M = 6378137.0
BOOSTER_LAT0 = 28.565000
BOOSTER_LON0 = -79.880000
BOOSTER_LZ1_LAT = 28.4858
BOOSTER_LZ1_LON = -80.5444

BOOSTER_MASS_DRY_KG = 25000.0
BOOSTER_MASS_PROP0_KG = 22000.0
BOOSTER_ISP_S = 288.0
BOOSTER_T_MAX_MPS2 = 36.0
BOOSTER_T_MIN_MPS2 = 1.5
BOOSTER_CDA_M2 = 32.0        # Retrograde booster + deployed titanium grid fins drag area
BOOSTER_CL_MAX_M2 = 18.0     # Grid-fin modulated aerodynamic side-force area (L/D_max ~ 0.56)
BOOSTER_MAX_AOA_DEG = 18.0   # Max aerodynamic glide angle of attack before stall clamp
BOOSTER_QBAR_GLIDE_PA = 1500.0
BOOSTER_BLEND_TOP_M = 3500.0
BOOSTER_BLEND_BOT_M = 800.0
BOOSTER_RADALT_LOCK_M = 3000.0

# Standardized mission windows (s)
BOOSTER_BLACKOUT_START_S = 95.0
BOOSTER_BLACKOUT_END_NOM_S = 165.0
BOOSTER_ENTRY_VIB_START_S = 100.0
BOOSTER_ENTRY_VIB_END_S = 155.0
BOOSTER_ENTRY_VIB_GRMS = 5.0
BOOSTER_TERM_VIB_START_S = 255.0
BOOSTER_TERM_VIB_END_S = 300.0
BOOSTER_TERM_VIB_GRMS = 2.5


def _skew_mat(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _atm_rho(alt_m: float) -> float:
    """Exponential US-Standard-like atmospheric density (kg/m^3)."""
    return 1.225 * math.exp(-max(float(alt_m), 0.0) / 8500.0)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    """C1 Hermite smoothstep mapping x from edge0 -> 0.0 to edge1 -> 1.0."""
    if abs(edge1 - edge0) < 1e-9:
        return 1.0 if x >= edge1 else 0.0
    t = float(np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def booster_lz1_enu() -> np.ndarray:
    """Exact Cape Canaveral LZ-1 ENU offset relative to (BOOSTER_LAT0, BOOSTER_LON0)."""
    cos0 = math.cos(BOOSTER_LAT0 * DEG2RAD)
    lz1_e = (BOOSTER_LZ1_LON - BOOSTER_LON0) * DEG2RAD * R_WGS84_M * cos0
    lz1_n = (BOOSTER_LZ1_LAT - BOOSTER_LAT0) * DEG2RAD * R_WGS84_M
    return np.array([lz1_e, lz1_n, 0.0], dtype=np.float64)


def booster_vib_grms_at(t_s: float) -> float:
    """Standardized booster high-G vibration RMS profile (g)."""
    if BOOSTER_ENTRY_VIB_START_S <= t_s <= BOOSTER_ENTRY_VIB_END_S:
        return BOOSTER_ENTRY_VIB_GRMS
    if BOOSTER_TERM_VIB_START_S <= t_s <= BOOSTER_TERM_VIB_END_S:
        return BOOSTER_TERM_VIB_GRMS
    return 0.15


def build_booster_rtls_aero_truth(duration_s: float = 300.0, fs_hz: float = 10.0) -> dict[str, Any]:
    """Build a physics-consistent 6-DOF Falcon-9-style Booster RTLS trajectory to LZ-1.

    Every acceleration segment respects exact rigid-body drag, grid-fin lift-to-drag,
    gravity (9.80665 m/s^2), Isp (288 s), and thrust ceiling (36 m/s^2):
      - 0..5 s    : Exo-atmospheric MECO separation & flip initiation (68 km)
      - 5..45 s   : Boostback burn (reverses eastward velocity toward LZ-1)
      - 45..100 s : High-altitude ballistic coast through ~89 km apogee
      - 100..155 s: Supersonic entry burn (5.0 g RMS vibration, plasma blackout)
      - 155..~245 s: Pure aerodynamic grid-fin glide (q_bar > 1.5 kPa, ZERO propellant burn)
      - <3.5 km   : Smoothly blended grid-fin -> TVC hover-slam touchdown at LZ-1
    """
    dt = 1.0 / float(fs_hz)
    n = int(round(duration_s * fs_hz)) + 1
    t = np.arange(n, dtype=np.float64) * dt
    pad = booster_lz1_enu()
    g_up = np.array([0.0, 0.0, G0], dtype=np.float64)

    p = np.array([0.0, 0.0, 68000.0], dtype=np.float64)
    v = np.array([110.0, 15.0, 650.0], dtype=np.float64)
    mp = BOOSTER_MASS_PROP0_KG
    R_cur = _align_z_axis(np.eye(3, dtype=np.float64), np.array([-0.92, -0.12, 0.37], dtype=np.float64))

    pos_w = np.zeros((n, 3), dtype=np.float64)
    vel_w = np.zeros((n, 3), dtype=np.float64)
    acc_w = np.zeros((n, 3), dtype=np.float64)
    f_b = np.zeros((n, 3), dtype=np.float64)
    R_wb = np.zeros((n, 3, 3), dtype=np.float64)
    w_b = np.zeros((n, 3), dtype=np.float64)
    qbar_pa = np.zeros(n, dtype=np.float64)
    vib_g = np.zeros(n, dtype=np.float64)
    phase_id = np.zeros(n, dtype=np.int32)
    mass_prop_hist = np.zeros(n, dtype=np.float64)

    landed = False
    for k in range(n):
        tk = float(t[k])
        pos_w[k] = p
        vel_w[k] = v
        R_wb[k] = R_cur
        mass_prop_hist[k] = mp
        vib_g[k] = 0.0 if landed else booster_vib_grms_at(tk)

        rho = _atm_rho(p[2])
        spd = float(np.linalg.norm(v))
        qbar = 0.5 * rho * spd * spd
        qbar_pa[k] = qbar
        if landed:
            f_b[k] = R_cur.T @ g_up
            continue

        m_tot = BOOSTER_MASS_DRY_KG + mp
        v_hat = v / max(spd, 1e-6)
        a_drag = -(qbar * BOOSTER_CDA_M2 / m_tot) * v_hat
        a_lift = np.zeros(3, dtype=np.float64)
        a_thr = np.zeros(3, dtype=np.float64)
        alt = float(p[2] - pad[2])

        if tk < 5.0:
            phase_id[k] = 0  # Flip / separation
        elif tk < 45.0:
            phase_id[k] = 1  # Boostback burn
            v_tgt = np.array([-445.0, -60.4, v[2]], dtype=np.float64)
            a_thr = (v_tgt - v) * 0.16
            a_thr[2] = 0.0
            am = float(np.linalg.norm(a_thr))
            if am > 22.0:
                a_thr *= 22.0 / am
        elif tk < 100.0:
            phase_id[k] = 2  # Exo-atmospheric coast
        elif tk < 155.0:
            phase_id[k] = 3  # Entry burn
            a_thr = -v_hat * 5.2
        elif qbar > BOOSTER_QBAR_GLIDE_PA and alt >= BOOSTER_BLEND_TOP_M:
            phase_id[k] = 4  # Pure aero grid-fin glide (zero propellant!)
            vz_down = max(-float(v[2]), 20.0)
            t_glide = max(1.0, (alt - BOOSTER_BLEND_TOP_M) / vz_down)
            e_xy = (pad[:2] - p[:2]) - v[:2] * t_glide
            a_lat = np.clip(2.0 * e_xy / (t_glide * t_glide + 20.0), -6.0, 6.0)
            a_req = np.array([a_lat[0], a_lat[1], 0.0], dtype=np.float64)
            a_req -= float(np.dot(a_req, v_hat)) * v_hat
            lm = float(np.linalg.norm(a_req))
            l_max = qbar * BOOSTER_CL_MAX_M2 / m_tot
            if lm > l_max:
                a_req *= l_max / max(lm, 1e-6)
            a_lift = a_req
        else:
            phase_id[k] = 5  # Blended TVC hover-slam
            w_tvc = _smoothstep(BOOSTER_BLEND_TOP_M, BOOSTER_BLEND_BOT_M, alt)
            vz_d = max(-float(v[2]), 5.0)
            a_net = 18.0
            t_go = max(1.8, (vz_d + math.sqrt(max(0.0, vz_d * vz_d + 2.0 * a_net * max(alt, 0.0)))) / a_net)
            a_cmd = 6.0 * (pad - p) / (t_go * t_go) + 4.0 * (-v) / t_go + g_up - a_drag
            if alt > 500.0 and qbar > 200.0:
                a_l = np.array([a_cmd[0], a_cmd[1], 0.0], dtype=np.float64)
                a_l -= float(np.dot(a_l, v_hat)) * v_hat
                lm = float(np.linalg.norm(a_l))
                l_max = qbar * BOOSTER_CL_MAX_M2 / m_tot
                if lm > l_max:
                    a_l *= l_max / max(lm, 1e-6)
                a_lift = (1.0 - 0.7 * w_tvc) * a_l
                a_cmd -= a_lift
            a_cmd[2] = max(float(a_cmd[2]), 0.25 * G0)
            am = float(np.linalg.norm(a_cmd))
            if am > BOOSTER_T_MAX_MPS2:
                a_cmd *= BOOSTER_T_MAX_MPS2 / am
            a_thr = a_cmd * max(w_tvc, 0.15 if alt < 2400.0 else 0.0)

        t_mag = float(np.linalg.norm(a_thr))
        if mp <= 1.0:
            a_thr = np.zeros(3, dtype=np.float64)
            t_mag = 0.0
        mdot = (m_tot * t_mag) / (BOOSTER_ISP_S * G0)
        mp = max(0.0, mp - mdot * dt)

        # Reference attitude: thrust axis during burns, retrograde AoA during glide
        if t_mag > 0.5:
            z_des = a_thr / t_mag
        elif spd > 10.0 and phase_id[k] >= 3:
            aoa_dir = -v_hat
            l_mag = float(np.linalg.norm(a_lift))
            if l_mag > 0.05 and qbar > 500.0:
                aoa_sin = float(np.clip(l_mag / max(qbar * (BOOSTER_CL_MAX_M2 / math.sin(BOOSTER_MAX_AOA_DEG * DEG2RAD)) / m_tot, 1e-6), 0.0, math.sin(BOOSTER_MAX_AOA_DEG * DEG2RAD)))
                aoa_dir = (-v_hat) * math.sqrt(max(0.0, 1.0 - aoa_sin * aoa_sin)) + (a_lift / l_mag) * aoa_sin
            z_des = aoa_dir
        else:
            z_des = np.array([-0.92, -0.12, 0.37], dtype=np.float64)

        R_tgt = _align_z_axis(R_cur, z_des)
        d_rv = Rotation.from_matrix(R_cur.T @ R_tgt).as_rotvec()
        d_ang = float(np.linalg.norm(d_rv))
        max_step = 0.85 * dt  # smooth <= 49 deg/s physical body slew rate
        if d_ang > max_step:
            d_rv *= max_step / d_ang
        R_next = R_cur @ _rotvec_to_mat(d_rv)
        f_specific_w = a_thr + a_drag + a_lift
        a_tot = f_specific_w - g_up
        acc_w[k] = a_tot
        f_b[k] = R_cur.T @ f_specific_w

        v_n = v + a_tot * dt
        p_n = p + 0.5 * (v + v_n) * dt
        if k > 100 and p_n[2] <= pad[2]:
            p = np.array([pad[0], pad[1], pad[2]], dtype=np.float64)
            v = np.zeros(3, dtype=np.float64)
            landed = True
        else:
            p, v, R_cur = p_n, v_n, R_next

    for k in range(n - 1):
        w_b[k] = Rotation.from_matrix(R_wb[k].T @ R_wb[k + 1]).as_rotvec() / dt
    w_b[-1] = w_b[-2]

    gnss_denied_mask = (t >= BOOSTER_BLACKOUT_START_S) & (t <= BOOSTER_BLACKOUT_END_NOM_S)
    return {
        "name": "booster_rtls_aero",
        "fs_hz": float(fs_hz),
        "t": t,
        "pos_w": pos_w,
        "vel_w": vel_w,
        "acc_w": acc_w,
        "R_wb": R_wb,
        "w_b": w_b,
        "f_b": f_b,
        "qbar_pa": qbar_pa,
        "vib_g_rms": vib_g,
        "phase_id": phase_id,
        "mass_prop_hist": mass_prop_hist,
        "pad_pos": pad,
        "lat0": BOOSTER_LAT0,
        "lon0": BOOSTER_LON0,
        "gnss_denied_mask": gnss_denied_mask,
    }


class InnovationClampedNavFilter:
    """15-state SO(3) Adaptive ESKF with Post-Blackout Huber/Mahalanobis Innovation Clamping
    and Progressive Covariance Annealing.

    Design invariant: step() accepts NO ground-truth state (`p_true`, `v_true`, `R_true`).
    Only noisy sensor measurements (`gnss_pos`, `radalt_m`, `raddop_vz_mps`, `w_meas`, `f_meas`).
    """

    def __init__(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        R0: np.ndarray,
        tier_key: str,
        huber_k: float = 3.0,
        anneal_r0: float = 16.0,
        anneal_tau_s: float = 2.4,
    ) -> None:
        self.p = p0.astype(np.float64).copy()
        self.v = v0.astype(np.float64).copy()
        self.R = R0.astype(np.float64).copy()
        self.ba = np.zeros(3, dtype=np.float64)
        self.bg = np.zeros(3, dtype=np.float64)
        self.g_up = np.array([0.0, 0.0, G0], dtype=np.float64)

        self.huber_k = float(huber_k)
        self.anneal_r0 = float(anneal_r0)
        self.anneal_tau_s = float(anneal_tau_s)

        self.step_count = 0
        self.in_blackout = False
        self.gnss_reacq_timer_s = 100.0
        self.radalt_locked = False
        self.radalt_reacq_timer_s = 100.0
        self.reacq_events = 0

        self.last_d_mahal = 0.0
        self.max_d_mahal = 0.0
        self.last_clamp_scale = 1.0
        self.last_step_jump_m = 0.0
        self.max_reacq_step_m = 0.0
        self.last_q_mult = 1.0
        self.last_r_mult = 1.0

        self._f_buf: list[np.ndarray] = []
        self._w_buf: list[np.ndarray] = []

        bg_std = {"stage1_v4_selfcal": 3e-5, "tactical_uncal_130": 6e-4, "consumer_mems": 2.5e-3}.get(
            tier_key, 3e-4
        )
        ba_std = {"stage1_v4_selfcal": 0.002, "tactical_uncal_130": 0.015, "consumer_mems": 0.04}.get(
            tier_key, 0.01
        )
        self.P = np.diag(
            [0.25**2] * 3 + [0.18**2] * 3 + [0.006**2] * 3 + [ba_std**2] * 3 + [bg_std**2] * 3
        ).astype(np.float64)

    def _clamped_update(
        self,
        y_res: np.ndarray,
        H: np.ndarray,
        R_cov: np.ndarray,
        anneal_factor: float = 1.0,
        use_clamp: bool = True,
        is_reacq: bool = False,
        vertical_only: bool = False,
    ) -> float:
        """Apply Joseph-form ESKF update with optional Mahalanobis/Huber clamping and annealing."""
        R_a = R_cov * max(float(anneal_factor), 1.0)
        m = y_res.shape[0]
        S = H @ self.P @ H.T + R_a
        if m == 1:
            s00 = max(float(S[0, 0]), 1e-12)
            d_mahal = abs(float(y_res[0])) / math.sqrt(s00)
        else:
            try:
                d2 = float(y_res.T @ np.linalg.solve(S, y_res))
            except np.linalg.LinAlgError:
                d2 = float(y_res.T @ np.linalg.pinv(S) @ y_res)
            d_mahal = math.sqrt(max(d2, 0.0))
        self.last_d_mahal = d_mahal
        self.max_d_mahal = max(self.max_d_mahal, d_mahal)

        scale = 1.0
        R_eff = R_a
        if use_clamp and d_mahal > self.huber_k:
            scale = self.huber_k / max(d_mahal, 1e-9)
            # Soft Huber weighting: gently inflate R_eff (capped) so large blackout residuals
            # pull in smoothly over multiple updates instead of latching out and diverging!
            R_eff = R_a * min(1.0 / max(scale, 0.1), 4.0)

        y_eff = y_res * scale
        self.last_clamp_scale = scale

        PHT = self.P @ H.T
        S_eff = H @ PHT + R_eff
        if m == 1:
            K = PHT / max(float(S_eff[0, 0]), 1e-12)
            dx = K[:, 0] * float(y_eff[0])
        else:
            try:
                K = np.linalg.solve(S_eff, PHT.T).T
            except np.linalg.LinAlgError:
                K = PHT @ np.linalg.pinv(S_eff)
            dx = K @ y_eff

        # Prevent 1-D vertical radar altimeter/Doppler updates from kicking horizontal
        # states through poorly-conditioned post-blackout cross-covariance P[0:2, 2].
        if vertical_only:
            vert_mask = np.zeros(15, dtype=bool)
            vert_mask[[2, 5, 11]] = True
            K[~vert_mask, :] = 0.0
            dx[~vert_mask] = 0.0

        # Extra safety bound on per-step correction during re-acquisition to prevent gimbal kick
        if use_clamp and is_reacq:
            dp_norm = float(np.linalg.norm(dx[0:3]))
            if dp_norm > 45.0:
                dx[0:3] *= 45.0 / dp_norm
            da_norm = float(np.linalg.norm(dx[6:9]))
            if da_norm > 0.03:
                dx[6:9] *= 0.03 / da_norm

        p_prev = self.p.copy()
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = self.R @ _rotvec_to_mat(dx[6:9])
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]

        # Exact full-matrix Joseph form guarantees symmetric PSD covariance for ANY gain K
        I_KH = np.eye(15, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_eff @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        jump = float(np.linalg.norm(self.p - p_prev))
        self.last_step_jump_m = jump
        if is_reacq:
            self.max_reacq_step_m = max(self.max_reacq_step_m, jump)
        return jump

    def step(
        self,
        dt: float,
        w_meas_rads: np.ndarray,
        f_meas_mps2: np.ndarray,
        tier_cfg: dict[str, Any],
        gnss_pos: np.ndarray | None,
        radalt_m: float | None,
        raddop_vz_mps: float | None = None,
        use_innovation_clamp: bool = True,
    ) -> dict[str, Any]:
        """Propagate 15-state ESKF and fuse available aiding with innovation-clamped re-acquisition."""
        self.step_count += 1
        self.gnss_reacq_timer_s = min(self.gnss_reacq_timer_s + dt, 100.0)
        self.radalt_reacq_timer_s = min(self.radalt_reacq_timer_s + dt, 100.0)

        self._f_buf.append(f_meas_mps2.copy())
        self._w_buf.append(w_meas_rads.copy())
        if len(self._f_buf) > 32:
            self._f_buf.pop(0)
            self._w_buf.pop(0)

        wm = w_meas_rads - self.bg
        fm = f_meas_mps2 - self.ba
        dR = _rotvec_to_mat(wm * dt)
        R_next = self.R @ dR
        a_w = 0.5 * (self.R @ fm + R_next @ fm) - self.g_up
        v_next = self.v + a_w * dt
        p_next = self.p + 0.5 * (self.v + v_next) * dt
        self.p, self.v, self.R = p_next, v_next, R_next

        # Adaptive vibration/shock Q/R inflation
        q_mult = 1.0
        r_mult = 1.0
        if len(self._f_buf) >= 8:
            f_arr = np.asarray(self._f_buf)
            w_arr = np.asarray(self._w_buf)
            f_std = float(np.std(np.linalg.norm(f_arr, axis=1)))
            w_std = float(np.std(np.linalg.norm(w_arr, axis=1)))
            f_pk = float(np.max(np.abs(np.linalg.norm(f_arr, axis=1) - G0)))
            q_mult = float(np.clip(1.0 + 0.75 * max(0.0, f_std - 0.35) + 0.22 * max(0.0, f_pk - 2.5), 1.0, 24.0))
            r_mult = float(np.clip(1.0 + 1.05 * max(0.0, f_std - 0.40) + 1.25 * max(0.0, w_std - 0.12), 1.0, 30.0))
        self.last_q_mult = q_mult
        self.last_r_mult = r_mult

        sig_a = max(float(tier_cfg["accel_noise_mps2"]), 0.005) * q_mult
        sig_g = max(float(tier_cfg["arw_dps_sqrt_hz"]) * DEG2RAD * 3.0, 5e-5) * q_mult

        F = np.eye(15, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -self.R @ _skew_mat(fm) * dt
        F[3:6, 9:12] = -self.R * dt
        F[6:9, 6:9] = dR.T
        F[6:9, 12:15] = -np.eye(3) * dt

        Q = np.zeros((15, 15), dtype=np.float64)
        Q[3:6, 3:6] = np.eye(3) * (sig_a**2) * dt
        Q[6:9, 6:9] = np.eye(3) * (sig_g**2) * dt
        Q[9:12, 9:12] = np.eye(3) * (2e-5**2) * dt
        Q[12:15, 12:15] = np.eye(3) * (max(float(tier_cfg["rrw_dps_sqrt_s"]) * DEG2RAD, 1e-7) ** 2) * dt
        self.P = F @ self.P @ F.T + Q

        self.last_step_jump_m = 0.0
        self.last_clamp_scale = 1.0

        # Track plasma blackout transitions
        if gnss_pos is None:
            self.in_blackout = True
        elif self.in_blackout:
            self.in_blackout = False
            self.gnss_reacq_timer_s = 0.0
            self.reacq_events += 1

        # 1) GNSS position update (5 Hz when unlocked) with progressive annealing after blackout
        if gnss_pos is not None and (self.step_count % 2 == 0):
            is_reacq = self.gnss_reacq_timer_s < 12.0
            anneal = (
                1.0 + (self.anneal_r0 - 1.0) * math.exp(-self.gnss_reacq_timer_s / self.anneal_tau_s)
                if (use_innovation_clamp and is_reacq)
                else 1.0
            )
            H_g = np.zeros((3, 15), dtype=np.float64)
            H_g[:, 0:3] = np.eye(3)
            R_g = np.eye(3) * ((0.8 * r_mult) ** 2)
            self._clamped_update(gnss_pos - self.p, H_g, R_g, anneal_factor=anneal, use_clamp=use_innovation_clamp, is_reacq=is_reacq)

        # 2) Terminal Radar Altimeter & Vertical Doppler lock (below 3 km)
        if radalt_m is not None:
            if not self.radalt_locked:
                self.radalt_locked = True
                self.radalt_reacq_timer_s = 0.0
                self.reacq_events += 1
            if self.step_count % 2 == 0:
                is_reacq = self.radalt_reacq_timer_s < 8.0
                anneal = (
                    1.0 + (self.anneal_r0 - 1.0) * math.exp(-self.radalt_reacq_timer_s / self.anneal_tau_s)
                    if (use_innovation_clamp and is_reacq)
                    else 1.0
                )
                H_alt = np.zeros((1, 15), dtype=np.float64)
                H_alt[0, 2] = 1.0
                R_alt = np.array([[(2.0 * r_mult) ** 2]], dtype=np.float64)
                self._clamped_update(
                    np.array([radalt_m - self.p[2]], dtype=np.float64),
                    H_alt,
                    R_alt,
                    anneal_factor=anneal,
                    use_clamp=use_innovation_clamp,
                    is_reacq=is_reacq,
                    vertical_only=True,
                )
                if raddop_vz_mps is not None:
                    H_vz = np.zeros((1, 15), dtype=np.float64)
                    H_vz[0, 5] = 1.0
                    R_vz = np.array([[(0.7 * r_mult) ** 2]], dtype=np.float64)
                    self._clamped_update(
                        np.array([raddop_vz_mps - self.v[2]], dtype=np.float64),
                        H_vz,
                        R_vz,
                        anneal_factor=anneal,
                        use_clamp=use_innovation_clamp,
                        is_reacq=is_reacq,
                        vertical_only=True,
                    )

        return {
            "p": self.p.copy(),
            "v": self.v.copy(),
            "R": self.R.copy(),
            "w_corr": wm.copy(),
            "p_std": np.sqrt(np.maximum(np.diag(self.P[:3, :3]), 0.0)),
            "d_mahal": self.last_d_mahal,
            "clamp_scale": self.last_clamp_scale,
            "step_jump_m": self.last_step_jump_m,
            "q_mult": q_mult,
            "r_mult": r_mult,
        }


# ---------------------------------------------------------------------------
# Flexible-Airframe Structural-Bending Dynamics & Cascaded RBJ Biquad Notch
# (14.2 Hz Mode 1 & 23.8 Hz Mode 2 @ 100 Hz inner TVC rate loop)
# ---------------------------------------------------------------------------
class CascadedBendingNotch:
    """Two cascaded 2nd-order Direct Form II Transposed RBJ biquad notch filters (3-axis)."""

    def __init__(
        self,
        fs_hz: float = 100.0,
        freqs_hz: tuple[float, float] = (14.2, 23.8),
        q_factors: tuple[float, float] = (4.0, 4.5),
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.freqs_hz = tuple(float(f) for f in freqs_hz)
        self.q_factors = tuple(float(q) for q in q_factors)
        self.sections: list[tuple[float, float, float, float, float]] = []
        for f0, q in zip(self.freqs_hz, self.q_factors, strict=True):
            w0 = 2.0 * math.pi * f0 / self.fs_hz
            cw = math.cos(w0)
            alpha = math.sin(w0) / (2.0 * q)
            a0 = 1.0 + alpha
            b0 = 1.0 / a0
            b1 = (-2.0 * cw) / a0
            b2 = 1.0 / a0
            a1 = (-2.0 * cw) / a0
            a2 = (1.0 - alpha) / a0
            self.sections.append((b0, b1, b2, a1, a2))
        self.reset()

    def reset(self) -> None:
        self._z1 = [np.zeros(3, dtype=np.float64) for _ in self.sections]
        self._z2 = [np.zeros(3, dtype=np.float64) for _ in self.sections]

    def step(self, x: np.ndarray) -> np.ndarray:
        """Filter one 3-axis body-rate sample (rad/s) at fs_hz."""
        y = np.asarray(x, dtype=np.float64)
        for idx, (b0, b1, b2, a1, a2) in enumerate(self.sections):
            out = b0 * y + self._z1[idx]
            self._z1[idx] = b1 * y - a1 * out + self._z2[idx]
            self._z2[idx] = b2 * y - a2 * out
            y = out
        return y

    def bode(self, freqs_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact complex frequency response H(e^{j*w}) -> (mag_db, phase_deg)."""
        w = 2.0 * math.pi * np.asarray(freqs_hz, dtype=np.float64) / self.fs_hz
        z_inv = np.exp(-1j * w)
        z_inv2 = z_inv * z_inv
        h = np.ones_like(z_inv, dtype=np.complex128)
        for b0, b1, b2, a1, a2 in self.sections:
            num = b0 + b1 * z_inv + b2 * z_inv2
            den = 1.0 + a1 * z_inv + a2 * z_inv2
            h *= num / den
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-9))
        phase_deg = np.degrees(np.angle(h))
        return mag_db, phase_deg


class StructuralBendingPlant:
    """2-mode lightly-damped launch-vehicle lateral structural bending dynamics (14.2 & 23.8 Hz)."""

    def __init__(
        self,
        fs_hz: float = 100.0,
        freqs_hz: tuple[float, float] = (14.2, 23.8),
        zetas: tuple[float, float] = (0.015, 0.020),
    ) -> None:
        self.fs_hz = float(fs_hz)
        self.dt = 1.0 / self.fs_hz
        self.omegas = tuple(2.0 * math.pi * float(f) for f in freqs_hz)
        self.zetas = tuple(float(z) for z in zetas)
        self.phi_imu = (1.0, 0.68)
        self.g_tvc = (4.5, 2.8)
        self.g_vib = (1.6, 1.0)
        self.reset()

    def reset(self) -> None:
        self.q = [np.zeros(2, dtype=np.float64) for _ in self.omegas]
        self.qd = [np.zeros(2, dtype=np.float64) for _ in self.omegas]
        self.phase_t = 0.0

    def step(
        self,
        tvc_torque_xy: np.ndarray,
        vib_g_rms: float,
        thrust_active: bool,
    ) -> np.ndarray:
        """Advance 2 flexible modes by dt=1/fs_hz and return 3-axis IMU structural bending rate (rad/s)."""
        self.phase_t += self.dt
        vib_scale = float(vib_g_rms) / 5.0
        exc_modes = (
            np.array(
                [
                    math.sin(self.omegas[0] * self.phase_t + 0.35),
                    math.cos(self.omegas[0] * self.phase_t - 0.50),
                ],
                dtype=np.float64,
            ),
            np.array(
                [
                    math.sin(self.omegas[1] * self.phase_t + 1.10),
                    math.cos(self.omegas[1] * self.phase_t + 0.25),
                ],
                dtype=np.float64,
            ),
        )
        tvc_xy = np.asarray(tvc_torque_xy[:2], dtype=np.float64) if thrust_active else np.zeros(2, dtype=np.float64)
        w_flex_xy = np.zeros(2, dtype=np.float64)
        for m, (wm, zm) in enumerate(zip(self.omegas, self.zetas, strict=True)):
            u_m = self.g_tvc[m] * tvc_xy + self.g_vib[m] * vib_scale * exc_modes[m]
            qdd = u_m - 2.0 * zm * wm * self.qd[m] - (wm * wm) * self.q[m]
            self.qd[m] = np.clip(self.qd[m] + qdd * self.dt, -2.5, 2.5)
            self.q[m] = self.q[m] + self.qd[m] * self.dt
            w_flex_xy += self.phi_imu[m] * self.qd[m]
        return np.array([w_flex_xy[0], w_flex_xy[1], 0.0], dtype=np.float64)


class AeroGridfinTVCPlant:
    """Two-Stage Falcon-9-Style RTLS 6-DOF Plant with Aerodynamic Grid-Fin Glide &
    Dynamic-Pressure Blended Terminal TVC Hover-Slam.

    STRICT ANTI-CHEAT INVARIANT:
      All guidance, blending, grid-fin AoA, and TVC commands inside step() depend
      EXCLUSIVELY on estimated (p_hat, v_hat, R_hat, w_hat) and mission reference.
      Ground truth (self.p, self.v, self.R, self.w) is used strictly for rigid-body
      integration, physical aero drag/lift calculation, and touchdown scoring.
    """

    def __init__(
        self,
        truth: dict[str, Any],
        k0: int = 0,
        aero_glide_enabled: bool = True,
        enable_flex_dynamics: bool = False,
        enable_bending_notch: bool = True,
    ) -> None:
        self.pad_pos = truth["pad_pos"].astype(np.float64).copy()
        self.pad_z = float(self.pad_pos[2])
        self.g_up = np.array([0.0, 0.0, G0], dtype=np.float64)
        self.aero_glide_enabled = bool(aero_glide_enabled)
        self.enable_flex_dynamics = bool(enable_flex_dynamics)
        self.enable_bending_notch = bool(enable_bending_notch)
        self.flex_plant = StructuralBendingPlant(fs_hz=100.0)
        self.bending_notch = CascadedBendingNotch(fs_hz=100.0)

        self.mass_dry = BOOSTER_MASS_DRY_KG
        self.mass_prop0 = BOOSTER_MASS_PROP0_KG
        self.isp_s = BOOSTER_ISP_S
        self.t_max_mps2 = BOOSTER_T_MAX_MPS2
        self.t_min_mps2 = BOOSTER_T_MIN_MPS2
        self.max_gimbal_deg = 14.0
        self.max_gimbal_rate_deg_s = 35.0
        self.max_fin_deg = 20.0

        self.kr_att = 5.2
        self.kw_rate = 3.8
        self.max_pad_miss_m = 25.0
        self.max_v_land_mps = 4.5
        self.max_tilt_land_deg = 8.0

        self.reset_from_truth(truth, k0)

    def reset_from_truth(self, truth: dict[str, Any], k0: int = 0) -> None:
        n = len(truth["t"])
        k = max(0, min(int(k0), n - 1))
        self.p = truth["pos_w"][k].astype(np.float64).copy()
        self.v = truth["vel_w"][k].astype(np.float64).copy()
        self.R = truth["R_wb"][k].astype(np.float64).copy()
        self.w = truth["w_b"][k].astype(np.float64).copy()
        self.f_b = truth["f_b"][k].astype(np.float64).copy()
        self.mass_prop = float(truth["mass_prop_hist"][k])

        self.terminated = False
        self.outcome = "BOOSTBACK"
        self.flight_mode = "BOOSTBACK"
        self.tvc_gimbal_deg = 0.0
        self.tvc_gimbal_cmd_prev = 0.0
        self.tvc_rate_cmd_deg_s = 0.0
        self.max_tvc_rate_cmd_deg_s = 0.0
        self.fin_defl_deg = 0.0
        self.w_aero_auth = 0.0
        self.w_tvc_auth = 1.0
        self.throttle_pct = 0.0
        self.qbar_pa = 0.0
        self.gridfin_glide_s = 0.0
        self.tilt_true_deg = 0.0
        self.max_tilt_deg = 0.0
        self.pad_miss_m = float(math.hypot(self.p[0] - self.pad_pos[0], self.p[1] - self.pad_pos[1]))
        self.agl_m = max(0.0, float(self.p[2] - self.pad_z))
        self.impact_speed_mps = 0.0
        self.impact_tilt_deg = 0.0
        self.est_att_err_deg = 0.0
        self.peak_att_err_deg = 0.0
        self.flex_plant.reset()
        self.bending_notch.reset()
        self._flex_in_sq = 0.0
        self._flex_filt_sq = 0.0
        self._flex_tvc_chatter_sq = 0.0
        self._flex_samples = 0
        self.peak_flex_tvc_rate_deg_s = 0.0
        self._prev_inner_gimbal_deg = 0.0
        self._prev_w_hat = self.w.copy()

    def step(
        self,
        dt: float,
        p_ref: np.ndarray,
        v_ref: np.ndarray,
        a_ref: np.ndarray,
        R_ref: np.ndarray,
        w_ref: np.ndarray,
        p_hat: np.ndarray,
        v_hat: np.ndarray,
        R_hat: np.ndarray,
        w_hat: np.ndarray,
        t_cur: float,
        t_end: float,
    ) -> dict[str, Any]:
        """Advance TRUE 6-DOF booster plant using control derived ONLY from estimated state."""
        if self.terminated:
            self.w = np.zeros(3, dtype=np.float64)
            self.v = np.zeros(3, dtype=np.float64)
            self.f_b = self.R.T @ self.g_up
            self.throttle_pct = 0.0
            self.tvc_gimbal_deg = 0.0
            self.fin_defl_deg = 0.0
            return self.telemetry()

        # Diagnostic only (never enters control equations!)
        e_att_diag = _rot_err_deg(self.R, R_hat)
        self.est_att_err_deg = e_att_diag
        self.peak_att_err_deg = max(self.peak_att_err_deg, e_att_diag)

        # ------------------------------------------------------------------
        # 1. Autopilot State Quantities (ESTIMATED STATE ONLY: p_hat, v_hat)
        # ------------------------------------------------------------------
        alt_hat = float(p_hat[2] - self.pad_z)
        spd_hat = float(np.linalg.norm(v_hat))
        v_hat_dir = v_hat / max(spd_hat, 1e-6)
        rho_hat = _atm_rho(alt_hat)
        qbar_hat = 0.5 * rho_hat * spd_hat * spd_hat
        a_drag_hat = -(qbar_hat * BOOSTER_CDA_M2 / max(self.mass_dry + self.mass_prop, 1.0)) * v_hat_dir

        t_cmd = 0.0
        w_aero = 0.0
        w_tvc = 1.0
        fin_cmd_deg = 0.0
        R_des = R_ref.copy()
        a_cmd_w = np.zeros(3, dtype=np.float64)

        if t_cur < 5.0:
            self.flight_mode = "FLIP_INIT"
            w_aero, w_tvc = 0.0, 0.2
            t_cmd = 0.0
            R_des = R_ref.copy()
        elif t_cur < 45.0:
            self.flight_mode = "BOOSTBACK"
            w_aero, w_tvc = 0.0, 1.0
            v_tgt = np.array([-445.0, -60.4, v_hat[2]], dtype=np.float64)
            a_bb = (v_tgt - v_hat) * 0.16
            a_bb[2] = 0.0
            am = float(np.linalg.norm(a_bb))
            if am > 22.0:
                a_bb *= 22.0 / am
            a_cmd_w = a_bb
            t_cmd = float(np.clip(np.linalg.norm(a_cmd_w), 0.0, self.t_max_mps2))
            if t_cmd > 0.4:
                R_des = _align_z_axis(R_hat, a_cmd_w / t_cmd)
        elif t_cur < 100.0:
            self.flight_mode = "EXO_COAST"
            w_aero, w_tvc = 0.0, 0.0
            t_cmd = 0.0
            R_des = R_ref.copy()
        elif t_cur < 155.0:
            self.flight_mode = "ENTRY_BURN"
            w_aero, w_tvc = 0.0, 1.0
            # Retrograde entry burn guided solely by estimated velocity direction v_hat_dir
            a_cmd_w = -v_hat_dir * 5.2
            t_cmd = float(np.clip(np.linalg.norm(a_cmd_w), 0.0, self.t_max_mps2))
            if t_cmd > 0.4:
                R_des = _align_z_axis(R_hat, a_cmd_w / t_cmd)
        elif self.aero_glide_enabled and alt_hat >= BOOSTER_BLEND_TOP_M and qbar_hat <= BOOSTER_QBAR_GLIDE_PA:
            # High-altitude ballistic coast between entry burn and atmospheric glide interface
            self.flight_mode = "ATM_ENTRY_COAST"
            w_aero, w_tvc = float(np.clip(qbar_hat / BOOSTER_QBAR_GLIDE_PA, 0.0, 1.0)), 0.0
            t_cmd = 0.0
            R_des = _align_z_axis(R_hat, -v_hat_dir)
        elif self.aero_glide_enabled and qbar_hat > BOOSTER_QBAR_GLIDE_PA and alt_hat >= BOOSTER_BLEND_TOP_M:
            # --------------------------------------------------------------
            # REGIME 1: PURE AERODYNAMIC GRID-FIN GLIDE (ZERO PROPELLANT!)
            # --------------------------------------------------------------
            self.flight_mode = "AERO_GRIDFIN_GLIDE"
            w_aero, w_tvc = 1.0, 0.0
            t_cmd = 0.0
            self.gridfin_glide_s += dt

            vz_down = max(-float(v_hat[2]), 20.0)
            t_glide = max(1.0, (alt_hat - BOOSTER_BLEND_TOP_M) / vz_down)
            e_xy = (self.pad_pos[:2] - p_hat[:2]) - v_hat[:2] * t_glide
            a_lat = np.clip(2.0 * e_xy / (t_glide * t_glide + 20.0), -6.0, 6.0)
            a_req = np.array([a_lat[0], a_lat[1], 0.0], dtype=np.float64)
            a_req -= float(np.dot(a_req, v_hat_dir)) * v_hat_dir
            l_mag = float(np.linalg.norm(a_req))
            l_cap = qbar_hat * BOOSTER_CL_MAX_M2 / max(self.mass_dry + self.mass_prop, 1.0)
            if l_mag > 0.05 and l_cap > 0.05:
                aoa_frac = float(np.clip(l_mag / l_cap, 0.0, 1.0))
                aoa_rad = math.asin(float(np.clip(aoa_frac * math.sin(BOOSTER_MAX_AOA_DEG * DEG2RAD), 0.0, 0.99)))
                fin_cmd_deg = aoa_frac * self.max_fin_deg
                z_des = (-v_hat_dir) * math.cos(aoa_rad) + (a_req / l_mag) * math.sin(aoa_rad)
                R_des = _align_z_axis(R_hat, z_des)
            else:
                R_des = _align_z_axis(R_hat, -v_hat_dir)
        else:
            # --------------------------------------------------------------
            # REGIME 2: SMOOTH DYNAMIC-PRESSURE BLENDED TVC HOVER-SLAM
            # --------------------------------------------------------------
            if self.aero_glide_enabled:
                w_tvc = _smoothstep(BOOSTER_BLEND_TOP_M, BOOSTER_BLEND_BOT_M, alt_hat)
                q_auth = float(np.clip(qbar_hat / 4000.0, 0.0, 1.0))
                w_aero = (1.0 - w_tvc) * q_auth
                self.flight_mode = "BLENDED_TRANSITION" if w_tvc < 0.95 else "TERMINAL_HOVERSLAM"
            else:
                # TVC-only baseline ablation (burns propellant during glide above 3.5 km)
                w_tvc = 1.0
                w_aero = 0.0
                self.flight_mode = "TVC_ONLY_GLIDE" if alt_hat >= BOOSTER_BLEND_TOP_M else "TERMINAL_HOVERSLAM"

            if not self.aero_glide_enabled and alt_hat >= BOOSTER_BLEND_TOP_M:
                vz_down = max(-float(v_hat[2]), 20.0)
                t_glide = max(1.0, (alt_hat - BOOSTER_BLEND_TOP_M) / vz_down)
                e_xy = (self.pad_pos[:2] - p_hat[:2]) - v_hat[:2] * t_glide
                a_lat = np.clip(2.0 * e_xy / (t_glide * t_glide + 20.0), -6.0, 6.0)
                a_cmd_w = np.array([a_lat[0], a_lat[1], 1.5], dtype=np.float64)
                t_cmd = float(np.clip(np.linalg.norm(a_cmd_w), self.t_min_mps2, 12.0))
                R_des = _align_z_axis(R_hat, a_cmd_w / max(t_cmd, 1e-6))
            else:
                vz_d = max(-float(v_hat[2]), 5.0)
                a_net = 18.0
                t_go = max(
                    1.8,
                    (vz_d + math.sqrt(max(0.0, vz_d * vz_d + 2.0 * a_net * max(alt_hat, 0.0)))) / a_net,
                )
                a_cmd_w = 6.0 * (self.pad_pos - p_hat) / (t_go * t_go) + 4.0 * (-v_hat) / t_go + self.g_up - a_drag_hat
                if w_aero > 0.05 and alt_hat > 500.0 and qbar_hat > 200.0:
                    a_l = np.array([a_cmd_w[0], a_cmd_w[1], 0.0], dtype=np.float64)
                    a_l -= float(np.dot(a_l, v_hat_dir)) * v_hat_dir
                    lm = float(np.linalg.norm(a_l))
                    l_cap = qbar_hat * BOOSTER_CL_MAX_M2 / max(self.mass_dry + self.mass_prop, 1.0)
                    if lm > 0.05:
                        a_aero_share = a_l * min(1.0, l_cap / lm) * (1.0 - 0.7 * w_tvc)
                        a_cmd_w -= a_aero_share
                        fin_cmd_deg = float(np.clip(np.linalg.norm(a_aero_share) / max(l_cap, 1e-6), 0.0, 1.0)) * self.max_fin_deg

                a_cmd_w[2] = max(float(a_cmd_w[2]), 0.25 * G0)
                # Final touchdown upright cone (real Falcon-9 vertical alignment below 120 m)
                if alt_hat < 120.0:
                    max_cone_deg = 2.5 + 15.5 * float(np.clip(alt_hat / 120.0, 0.0, 1.0))
                    a_h = math.hypot(float(a_cmd_w[0]), float(a_cmd_w[1]))
                    a_h_cap = float(a_cmd_w[2]) * math.tan(max_cone_deg * DEG2RAD)
                    if a_h > a_h_cap > 0.0:
                        s_c = a_h_cap / a_h
                        a_cmd_w[0] *= s_c
                        a_cmd_w[1] *= s_c
                    # Keep gentle decisive descent onto pad instead of hovering sideways
                    if alt_hat < 18.0 and v_hat[2] > -1.2:
                        a_cmd_w[2] = min(float(a_cmd_w[2]), G0 - 1.1)
                am = float(np.linalg.norm(a_cmd_w))
                if am > self.t_max_mps2:
                    a_cmd_w *= self.t_max_mps2 / am
                # Smooth dynamic-pressure blend: minimum 15% throttle once below 2.4 km so suicide burn always engages
                t_blend = max(w_tvc, 0.15 if alt_hat < 2400.0 else 0.0)
                t_cmd = float(np.linalg.norm(a_cmd_w)) * t_blend
                if t_cmd > 0.3:
                    R_des = _align_z_axis(R_hat, a_cmd_w / max(float(np.linalg.norm(a_cmd_w)), 1e-6))

        if self.mass_prop <= 1.0:
            t_cmd = 0.0

        self.w_aero_auth = float(w_aero)
        self.w_tvc_auth = float(w_tvc)
        self.fin_defl_deg = float(fin_cmd_deg)

        # ------------------------------------------------------------------
        # 2. Attitude Controller (USES ONLY R_hat, w_hat — NEVER self.R!)
        # ------------------------------------------------------------------
        e_R_hat = _vee_so3(R_des.T @ R_hat)
        max_alpha = 2.4
        if self.enable_flex_dynamics:
            # 100 Hz inner rate-loop structural-bending dynamics + cascaded 14.2/23.8 Hz RBJ notch
            n_sub = max(1, int(round(dt * self.flex_plant.fs_hz)))
            dt_sub = dt / n_sub
            vib_g_now = booster_vib_profile_g_rms(t_cur)
            thrust_on = t_cmd > 0.3
            alpha_acc = np.zeros(3, dtype=np.float64)
            w_hat_prev = self._prev_w_hat
            alpha_base = np.clip(-self.kr_att * e_R_hat - self.kw_rate * (w_hat - w_ref), -max_alpha, max_alpha)
            tvc_xy_inner = alpha_base[:2] * 0.04
            for sub_i in range(n_sub):
                frac = (sub_i + 1) / n_sub
                w_rigid_sub = w_hat_prev + frac * (w_hat - w_hat_prev)
                w_flex = self.flex_plant.step(tvc_xy_inner, vib_g_now, thrust_on)
                w_sensed = w_rigid_sub + w_flex
                w_notched = self.bending_notch.step(w_sensed) if self.enable_bending_notch else w_sensed
                w_flex_out = w_notched - w_rigid_sub
                if thrust_on and vib_g_now >= 1.5:
                    self._flex_in_sq += float(np.dot(w_flex, w_flex))
                    self._flex_filt_sq += float(np.dot(w_flex_out, w_flex_out))
                    self._flex_samples += 1
                a_sub = np.clip(-self.kr_att * e_R_hat - self.kw_rate * (w_notched - w_ref), -max_alpha, max_alpha)
                alpha_acc += a_sub
                g_sub = (
                    float(np.clip(math.hypot(a_sub[0], a_sub[1]) / max_alpha, 0.0, 1.0))
                    * self.max_gimbal_deg
                    * (1.0 if thrust_on else 0.0)
                )
                g_rate_sub = abs(g_sub - self._prev_inner_gimbal_deg) / max(dt_sub, 1e-6)
                self._prev_inner_gimbal_deg = g_sub
                if thrust_on and vib_g_now >= 1.5:
                    self._flex_tvc_chatter_sq += g_rate_sub * g_rate_sub
                    self.peak_flex_tvc_rate_deg_s = max(self.peak_flex_tvc_rate_deg_s, g_rate_sub)
                tvc_xy_inner = (a_sub[:2] - alpha_base[:2]) * 0.08 + alpha_base[:2] * 0.04
            self._prev_w_hat = w_hat.copy()
            alpha_cmd = np.clip(alpha_acc / n_sub, -max_alpha, max_alpha)
        else:
            e_w_hat = w_hat - w_ref
            alpha_cmd = -self.kr_att * e_R_hat - self.kw_rate * e_w_hat
            alpha_cmd = np.clip(alpha_cmd, -max_alpha, max_alpha)

        # Raw TVC gimbal demand (records step-kick spike if state estimate jumps!)
        raw_gimbal_deg = (
            float(np.clip(math.hypot(alpha_cmd[0], alpha_cmd[1]) / max_alpha, 0.0, 1.0))
            * self.max_gimbal_deg
            * (1.0 if t_cmd > 0.3 else 0.0)
        )
        raw_rate = abs(raw_gimbal_deg - self.tvc_gimbal_cmd_prev) / max(dt, 1e-6)
        self.tvc_rate_cmd_deg_s = float(raw_rate)
        self.max_tvc_rate_cmd_deg_s = max(self.max_tvc_rate_cmd_deg_s, self.tvc_rate_cmd_deg_s)

        # Rate-limited physical TVC actuator deflection
        max_dg = self.max_gimbal_rate_deg_s * dt
        gimbal_deg = float(np.clip(raw_gimbal_deg, self.tvc_gimbal_cmd_prev - max_dg, self.tvc_gimbal_cmd_prev + max_dg))
        self.tvc_gimbal_cmd_prev = gimbal_deg
        self.tvc_gimbal_deg = gimbal_deg
        self.throttle_pct = float(100.0 * t_cmd / max(self.t_max_mps2, 1e-6))

        # ------------------------------------------------------------------
        # 3. Integrate TRUE 6-DOF Rigid-Body Dynamics (Drag + Grid-Fin Lift + TVC)
        # ------------------------------------------------------------------
        w_next = np.clip(self.w + alpha_cmd * dt, -3.5, 3.5)
        w_mid = 0.5 * (self.w + w_next)
        R_next = self.R @ _rotvec_to_mat(w_mid * dt)
        # Update true midpoint velocity integration using exact trapezoid
        R_mid = self.R @ _rotvec_to_mat(0.5 * w_mid * dt)

        m_tot = self.mass_dry + self.mass_prop
        rho_true = _atm_rho(self.p[2] - self.pad_z)
        spd_true = float(np.linalg.norm(self.v))
        qbar_true = 0.5 * rho_true * spd_true * spd_true
        self.qbar_pa = qbar_true
        v_true_hat = self.v / max(spd_true, 1e-6)

        a_drag_true = -(qbar_true * BOOSTER_CDA_M2 / m_tot) * v_true_hat
        # Real aerodynamic side-force from TRUE body axis AoA vs TRUE retrograde flow
        a_lift_true = np.zeros(3, dtype=np.float64)
        if qbar_true > 50.0 and spd_true > 5.0:
            u_body = R_mid[:, 2]
            retro = -v_true_hat
            sin_aoa_vec = u_body - float(np.dot(u_body, retro)) * retro
            sin_aoa = float(np.linalg.norm(sin_aoa_vec))
            if sin_aoa > 1e-4:
                sin_max = math.sin(BOOSTER_MAX_AOA_DEG * DEG2RAD)
                cl_alpha_area = BOOSTER_CL_MAX_M2 / sin_max
                l_mag_true = min(qbar_true * cl_alpha_area * sin_aoa / m_tot, qbar_true * BOOSTER_CL_MAX_M2 / m_tot)
                a_lift_true = (sin_aoa_vec / sin_aoa) * l_mag_true

        a_thr_true = R_mid @ np.array([0.0, 0.0, t_cmd], dtype=np.float64)
        f_specific_w = a_thr_true + a_drag_true + a_lift_true
        a_true_w = f_specific_w - self.g_up

        v_next = self.v + a_true_w * dt
        p_next = self.p + 0.5 * (self.v + v_next) * dt

        mdot = (m_tot * t_cmd) / max(self.isp_s * G0, 1.0)
        self.mass_prop = max(0.0, self.mass_prop - mdot * dt)

        self.p = p_next
        self.v = v_next
        self.R = R_next
        self.w = w_next
        self.f_b = R_mid.T @ f_specific_w

        z_world_body = self.R[:, 2]
        self.tilt_true_deg = float(math.degrees(math.acos(float(np.clip(z_world_body[2], -1.0, 1.0)))))
        self.max_tilt_deg = max(self.max_tilt_deg, self.tilt_true_deg)
        self.pad_miss_m = float(math.hypot(self.p[0] - self.pad_pos[0], self.p[1] - self.pad_pos[1]))
        self.agl_m = float(self.p[2] - self.pad_z)

        spd = float(np.linalg.norm(self.v))
        if (self.agl_m <= 0.0 and t_cur > 20.0) or (t_cur >= t_end - 0.15):
            self.p[2] = max(self.p[2], self.pad_z)
            self.agl_m = max(0.0, float(self.p[2] - self.pad_z))
            self.impact_speed_mps = spd
            self.impact_tilt_deg = self.tilt_true_deg
            self.terminated = True
            if (
                self.pad_miss_m <= self.max_pad_miss_m
                and self.impact_speed_mps <= self.max_v_land_mps
                and self.impact_tilt_deg <= self.max_tilt_land_deg
                and self.mass_prop >= 0.0
            ):
                self.outcome = "PINPOINT TOUCHDOWN"
            elif self.impact_tilt_deg > 28.0:
                self.outcome = "TIP-OVER CRASH"
            elif self.pad_miss_m > 120.0:
                self.outcome = "OFF-PAD CRASH"
            elif self.impact_speed_mps > self.max_v_land_mps * 2.0:
                self.outcome = "HARD IMPACT CRASH"
            else:
                self.outcome = "HARD LANDING (MARGINAL)"
        elif self.tilt_true_deg > 88.0 and t_cur > 245.0:
            self.impact_speed_mps = spd
            self.impact_tilt_deg = self.tilt_true_deg
            self.terminated = True
            self.outcome = "TIP-OVER LOSS OF CONTROL"
        else:
            self.outcome = self.flight_mode

        return self.telemetry()

    def flex_metrics(self) -> dict[str, float]:
        """Return empirical 100 Hz structural-bending notch rejection and TVC chatter metrics."""
        n = max(self._flex_samples, 1)
        in_rms = math.sqrt(self._flex_in_sq / n) * RAD2DEG
        filt_rms = math.sqrt(self._flex_filt_sq / n) * RAD2DEG
        rej_db = 20.0 * math.log10(max(filt_rms, 1e-9) / max(in_rms, 1e-9)) if in_rms > 1e-9 else 0.0
        chatter_rms = math.sqrt(self._flex_tvc_chatter_sq / n)
        return {
            "flex_in_rms_dps": round(in_rms, 3),
            "flex_filt_rms_dps": round(filt_rms, 3),
            "notch_rej_db": round(rej_db, 2),
            "tvc_chatter_rms_deg_s": round(chatter_rms, 2),
            "peak_flex_tvc_rate_deg_s": round(float(self.peak_flex_tvc_rate_deg_s), 2),
        }

    def telemetry(self) -> dict[str, Any]:
        return {
            "active": True,
            "terminated": bool(self.terminated),
            "outcome": str(self.outcome),
            "flight_mode": str(self.flight_mode),
            "tvc_gimbal_deg": round(float(self.tvc_gimbal_deg), 2),
            "tvc_rate_cmd_deg_s": round(float(self.tvc_rate_cmd_deg_s), 2),
            "fin_defl_deg": round(float(self.fin_defl_deg), 2),
            "w_aero_auth": round(float(self.w_aero_auth), 3),
            "w_tvc_auth": round(float(self.w_tvc_auth), 3),
            "qbar_kpa": round(float(self.qbar_pa) / 1000.0, 2),
            "throttle_pct": round(float(self.throttle_pct), 1),
            "tilt_true_deg": round(float(self.tilt_true_deg), 2),
            "pad_miss_m": round(float(self.pad_miss_m), 2),
            "agl_m": round(max(0.0, float(self.agl_m)), 1),
            "speed_mps": round(float(np.linalg.norm(self.v)), 2),
            "impact_speed_mps": round(float(self.impact_speed_mps), 2),
            "impact_tilt_deg": round(float(self.impact_tilt_deg), 2),
            "prop_rem_kg": round(float(self.mass_prop), 1),
            "est_att_err_deg": round(float(self.est_att_err_deg), 2),
        }


# ---------------------------------------------------------------------------
# Booster RTLS standardized vibration, VRE, and blackout telemetry helpers
# (shared by host/imu_live_web.py LZ-1 landing-ellipse readout & MC runner)
# ---------------------------------------------------------------------------
BOOSTER_SAFE_MISS_M = 25.0
BOOSTER_GNSS_BLACKOUT_NOMINAL: tuple[float, float] = (95.0, 165.0)
BOOSTER_VRE_DPH_PER_G2: dict[str, float] = {
    "stage1_v4_selfcal": 0.15,
    "tactical_uncal_130": 1.80,
    "consumer_mems": 12.00,
}


def booster_vib_profile_g_rms(t_s: float) -> float:
    """Standardized Booster RTLS RMS vibration envelope (5.0 g entry burn, 2.5 g landing burn)."""
    if 100.0 <= t_s <= 155.0:
        return 5.0
    if 255.0 <= t_s <= 300.0:
        return 2.5
    if 65.0 <= t_s < 100.0 or 155.0 < t_s < 255.0:
        return 0.35
    return 0.25


def booster_vre_bias_dps(t_s: float, tier_key: str) -> np.ndarray:
    """3-axis deterministic Vibration Rectification Error gyro bias vector (deg/s)."""
    vib_g = booster_vib_profile_g_rms(t_s)
    k_vre = BOOSTER_VRE_DPH_PER_G2.get(tier_key, BOOSTER_VRE_DPH_PER_G2["stage1_v4_selfcal"])
    mag_dps = (k_vre * (vib_g**2)) / 3600.0
    # Normalized 3-axis structural coupling projection
    return mag_dps * np.array([0.70, -0.55, 0.45], dtype=np.float64)

