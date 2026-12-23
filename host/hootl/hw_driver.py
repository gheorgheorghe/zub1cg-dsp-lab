"""ZUBoard 1CG PL AXI-Lite/DMA hardware driver and Cortex-R5F IPC mailbox mixin."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from host.generate_hil_imu_csvs import (
    CTRL_AGC,
    CTRL_AXIS_BCAST,
    CTRL_AXIS_SEL_SHIFT,
    CTRL_CLQ,
    CTRL_CLQ_SLEW_FREEZE,
    CTRL_FTR,
    CTRL_NOTCH_2F0,
    CTRL_PI_LOAD,
    CTRL_PLL,
    CTRL_RUN,
    CTRL_STATE_LOAD,
    CTRL_STREAM_RATE,
    CTRL_TRIAD_EN,
    REG_CLQ_DECOUPLE_K,
    REG_DRIVE_PHI_BASE,
    REG_DRIVE_PHI_FREQCO,
    REG_NOISE_AMP,
    REG_NOISE_SEED,
    REG_RRW_STEP,
    REG_SLEW_SX_THRESH,
    REG_SY_SETPOINT,
    program_triad_base_single_pass,
    set_plant_g_shift_atomic,
    set_turbo_decim,
)
from host.gyro_dashboard import (
    HIL_FS_HZ,
    SMALL_COEFF_FRAC,
    _to_s36,
    decode_hw_frames,
    default_lpf_shift_for_fs,
    pack_rrw_notch_reg,
    scale_tier_noise_for_fs,
    tcn_fs_shift_for_fs,
)
from host.imu_client import (
    IMU_CMD_FLAG_AI_ADAPT,
    IMU_CMD_FLAG_BARO_VALID,
    IMU_CMD_FLAG_GNSS_VALID,
    IMU_CMD_FLAG_ODO_VALID,
    IMU_CMD_FLAG_RESET,
    IMU_CMD_FLAG_SPHERICAL,
    IMU_CMD_FLAG_ZUPT_HINT,
    ImuNavCmd,
)
from model.mems_gyro_model import DEG2RAD

STAGE1_V4_VERSION = 0x5A550104
CTRL_PL_TCN_EN = 1 << 15
CTRL_PL_TCN_TEMP_OVR = 1 << 16
REG_TCN_BIAS_MDPH = 0xF0
REG_TCN_STATUS = 0xF4
REG_TCN_TEMP_Q8 = 0xF8
REG_TCN_BIAS_RAW_MDPH = 0xFC
VALID_FS_HIL_HZ = (125_000.0, 200_000.0, 250_000.0, 500_000.0, 1_000_000.0)


def _s32_from_u32(val: int) -> int:
    v = int(val) & 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


class HardwareDriverMixin:
    """AXI-Lite register programming, 3-axis DMA streaming, and Cortex-R5F IPC bridge."""

    @staticmethod
    def _clamp_boxcar_log2(boxcar_log2: int, decim: int) -> int:
        k = int(boxcar_log2)
        if k <= 0 or decim <= 1:
            return 0
        max_k = min(14, int(math.floor(math.log2(decim))))
        return min(k, max_k)

    @staticmethod
    def _format_pl_regs(
        ctrl_val: int,
        decim_val: int,
        tempco_val: int,
        noise_amp_val: int,
        source: str,
        tcn_bias_u32: int = 0,
        tcn_status_u32: int = 0,
        has_pl_tcn: bool = False,
    ) -> dict[str, Any]:
        c_u32 = int(ctrl_val) & 0xFFFFFFFF
        d_u32 = int(decim_val) & 0xFFFFFFFF
        t_u32 = int(tempco_val) & 0xFFFFFF
        n_u32 = int(noise_amp_val) & 0xFFFFFFFF
        tb_u32 = int(tcn_bias_u32) & 0xFFFFFFFF
        ts_u32 = int(tcn_status_u32) & 0xFFFFFFFF
        return {
            "ctrl_u32": c_u32,
            "ctrl_hex": f"0x{c_u32 & 0xFFFF:04X}",
            "ctrl_b10": (c_u32 >> 10) & 1,
            "ctrl_b11": (c_u32 >> 11) & 1,
            "ctrl_b15": (c_u32 >> 15) & 1,
            "decim_u32": d_u32,
            "decim_hex": f"0x{d_u32:08X}",
            "boxcar_nibble": (d_u32 >> 20) & 0xF,
            "tempco_u32": t_u32,
            "tempco_hex": f"0x{t_u32:06X}",
            "noise_amp_u32": n_u32,
            "noise_amp_hex": f"0x{n_u32:08X}",
            "has_pl_tcn": bool(has_pl_tcn),
            "tcn_bias_mdph": _s32_from_u32(tb_u32),
            "tcn_bias_hex": f"0x{tb_u32:08X}",
            "tcn_status_hex": f"0x{ts_u32:08X}",
            "tcn_source": "pl_int8_silicon" if has_pl_tcn else "host_tcn_twin",
            "source": source,
        }

    def _readback_live_pl_regs(self) -> None:
        """Read back live PL AXI-Lite control/config registers directly from ZUBoard 1CG."""
        if self.mock or self.client is None:
            return
        c = self.client
        try:
            ctrl_val = int(c.reg_read(0x00))
            decim_val = int(c.reg_read(0x04))
            tempco_val = int(c.reg_read(REG_DRIVE_PHI_FREQCO))
            noise_amp_val = int(c.reg_read(REG_NOISE_AMP))
            tcn_bias_val = int(c.reg_read(REG_TCN_BIAS_MDPH)) if self.has_pl_tcn else 0
            tcn_status_val = int(c.reg_read(REG_TCN_STATUS)) if self.has_pl_tcn else 0
            self.pl_reg_readback = self._format_pl_regs(
                ctrl_val, decim_val, tempco_val, noise_amp_val, source="live_axil_readback",
                tcn_bias_u32=tcn_bias_val, tcn_status_u32=tcn_status_val, has_pl_tcn=self.has_pl_tcn,
            )
        except Exception:
            pass

    def _compute_mock_pl_regs(self, cfg: dict[str, Any], tier_cfg: dict[str, Any], fs_hz: float) -> dict[str, Any]:
        fs_hil = float(cfg.get("fs_hil_hz", HIL_FS_HZ))
        lpf_shift = default_lpf_shift_for_fs(fs_hil)
        osr = max(1, int(round(100.0 / fs_hz))) if fs_hz < 100.0 else 1
        fs_hw = fs_hz * osr
        decim = max(1, int(round(fs_hil / fs_hw)))
        eff_box = self._clamp_boxcar_log2(cfg["boxcar_log2"], decim)
        use_notch = bool(cfg["notch_2f0"]) and abs(fs_hil - HIL_FS_HZ) < 1.0
        ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if use_notch else 0)
        ctrl_val = (
            CTRL_TRIAD_EN
            | CTRL_RUN
            | CTRL_STREAM_RATE
            | ctrl_en
            | (CTRL_CLQ_SLEW_FREEZE if cfg["slew_freeze"] else 0)
            | (CTRL_PL_TCN_EN if cfg["tcn_comp"] else 0)
        )
        decim_val = (
            ((self.turbo_div & 0xFF) << 24)
            | ((eff_box & 0xF) << 20)
            | ((lpf_shift & 0xF) << 16)
            | (decim & 0xFFFF)
        )
        k_deg_per_hz = 0.020
        k_phi_reg = int(round((k_deg_per_hz * DEG2RAD * (1 << 22)) * (1 << 22) / ((2**40) / fs_hil)))
        tempco_val = (k_phi_reg & 0xFFFFFF) if cfg["tempco"] else 0
        adc_n, frc_n, _ = scale_tier_noise_for_fs(tier_cfg, fs_hil)
        noise_amp_val = ((adc_n & 0xFFFF) << 16) | (frc_n & 0xFFFF)
        return self._format_pl_regs(ctrl_val, decim_val, tempco_val, noise_amp_val, source="mock_reg_model")

    def _program_live_triad(
        self,
        tier_cfg: dict[str, Any],
        w0_dps: np.ndarray,
        tempco_en: bool,
        slew_freeze_en: bool,
        fs_out_hz: float,
        notch_2f0_en: bool = True,
        boxcar_log2: int = 13,
        fs_hil_hz: float = HIL_FS_HZ,
    ) -> None:
        """Configure live 200+ MHz XCZU1CG 3-Axis Lockstep Triad in ONE clean register pass."""
        self._fs_hil_hz = float(fs_hil_hz)
        self._lpf_shift = default_lpf_shift_for_fs(self._fs_hil_hz)
        self._cor_scale = 0.5 * (2.0 * self.p.angular_gain * DEG2RAD) / self._fs_hil_hz * float(1 << SMALL_COEFF_FRAC)
        self._osr = max(1, int(round(100.0 / fs_out_hz))) if fs_out_hz < 100.0 else 1
        self._fs_hw = fs_out_hz * self._osr
        if self.mock or self.client is None:
            return
        c = self.client
        p = self.p
        decim = max(1, int(round(self._fs_hil_hz / self._fs_hw)))
        eff_box = self._clamp_boxcar_log2(boxcar_log2, decim)
        tier2 = bool(self.has_tier2_ftrt)
        use_notch = bool(notch_2f0_en) and (tier2 or abs(self._fs_hil_hz - HIL_FS_HZ) < 1.0)
        tcn_sh = tcn_fs_shift_for_fs(self._fs_hil_hz) if tier2 else None
        tcn_sh_bits = ((tcn_sh & 0x3) << 19) if tcn_sh is not None else 0
        ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if use_notch else 0) | tcn_sh_bits

        program_triad_base_single_pass(
            c,
            p,
            decim=decim,
            lpf_shift=self._lpf_shift,
            turbo_div=self.turbo_div,
            boxcar_log2=eff_box,
            split_hz=tier_cfg["split_hz"],
            ctrl_en=ctrl_en,
            pkt_frames=16,
            fs_hil_hz=self._fs_hil_hz,
            use_batch_write=tier2,
        )

        self._write_live_tier_regs(
            tier_cfg, tempco_en, slew_freeze_en, w0_dps=w0_dps, init_mode=True,
            notch_2f0_en=notch_2f0_en, boxcar_log2=eff_box,
        )

        # Drive PL INT8 TCN via Q8.8 dT from live PLL self-thermometry (avoids 40-bit vs 32-bit NCO saturation)
        tcn_ovr_bit = CTRL_PL_TCN_TEMP_OVR if self.has_pl_tcn else 0
        if self.has_pl_tcn:
            dT0_q8 = max(-32768, min(32767, int(round((self.thermal_temp_c - 25.0) * 256.0))))
            c.reg_write(REG_CLQ_DECOUPLE_K, ((dT0_q8 & 0xFFFF) << 16))
        c.reg_write(0x00, CTRL_AXIS_BCAST | ctrl_en | CTRL_STATE_LOAD | CTRL_PI_LOAD)
        ctrl_triad_base = (
            CTRL_TRIAD_EN
            | CTRL_RUN
            | ctrl_en
            | (CTRL_PL_TCN_EN if self.cfg.get("tcn_comp", True) else 0)
            | tcn_ovr_bit
        )
        self._ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if slew_freeze_en else 0)
        c.reg_write(0x00, ctrl_triad_base)
        clk_scale = (200e6 / max(self.pl_clk_hz, 1e6)) * (self.turbo_div / 32.0)
        time.sleep(max(0.03, 0.18 * (self._fs_hil_hz / HIL_FS_HZ) * clk_scale))
        _ = c.capture_words(16 * 24)

        c.reg_write(0x00, self._ctrl_triad_stream)
        tx0 = np.round(w0_dps * self._cor_scale).astype(np.int64).astype(np.int32).astype("<u4")
        _ = c.dma_stream(np.tile(tx0, 16), 16 * 24)
        self._last_df_hw = 0.0
        self._readback_live_pl_regs()

    def _write_live_tier_regs(
        self,
        tier_cfg: dict[str, Any],
        tempco_en: bool,
        slew_freeze_en: bool,
        w0_dps: np.ndarray | None = None,
        init_mode: bool = False,
        notch_2f0_en: bool = True,
        boxcar_log2: int = 13,
    ) -> None:
        """Update PL tier, tempco, slew-freeze, CTRL[10] notch, and REG_DECIM[23:20] boxcar live on silicon."""
        if self.mock or self.client is None:
            return
        c = self.client
        p = self.p
        fs_hil = self._fs_hil_hz
        decim = max(1, int(round(fs_hil / self._fs_hw)))
        eff_box = self._clamp_boxcar_log2(boxcar_log2, decim)
        tier2 = bool(self.has_tier2_ftrt)
        use_notch = bool(notch_2f0_en) and (tier2 or abs(fs_hil - HIL_FS_HZ) < 1.0)
        tcn_sh = tcn_fs_shift_for_fs(fs_hil) if tier2 else None
        tcn_sh_bits = ((tcn_sh & 0x3) << 19) if tcn_sh is not None else 0
        ctrl_en = CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR | (CTRL_NOTCH_2F0 if use_notch else 0) | tcn_sh_bits
        k_deg_per_hz = 0.020
        k_phi_reg = int(round((k_deg_per_hz * DEG2RAD * (1 << 22)) * (1 << 22) / ((2**40) / fs_hil)))

        pairs: list[tuple[int, int]] = []
        if not init_mode:
            decim_reg = (
                ((int(self.turbo_div) & 0xFF) << 24)
                | ((int(eff_box) & 0xF) << 20)
                | ((int(self._lpf_shift) & 0xF) << 16)
                | (int(decim) & 0xFFFF)
            )
            pairs.append((0x00, CTRL_AXIS_BCAST | ctrl_en))
            pairs.append((0x04, decim_reg))

        adc_n, frc_n, rrw_n = scale_tier_noise_for_fs(tier_cfg, fs_hil, rrw_max=(0xFFFFF if tier2 else 65535))
        rrw_reg = pack_rrw_notch_reg(rrw_n, fs_hil, p.f0_hz, tier2=tier2)
        sy_sp = int(round(tier_cfg["sy_setpoint_frac"] * (1 << 22))) & 0xFFFFFF
        df_t = p.df_per_c_hz * (self.thermal_temp_c - 25.0)
        phi_base_lsb = int(tier_cfg.get("drive_phi_base_lsb", 0))
        phi_t_lsb = int(round((-k_deg_per_hz * df_t * DEG2RAD) * (1 << 22)))
        pairs.extend([
            (REG_NOISE_AMP, ((adc_n & 0xFFFF) << 16) | (frc_n & 0xFFFF)),
            (REG_RRW_STEP, rrw_reg),
            (REG_SY_SETPOINT, sy_sp),
            (REG_SLEW_SX_THRESH, 1200),
            (REG_CLQ_DECOUPLE_K, 0),
            (REG_DRIVE_PHI_FREQCO, (k_phi_reg & 0xFFFFFF) if tempco_en else 0),
            (REG_DRIVE_PHI_BASE, (phi_base_lsb + phi_t_lsb) & 0xFFFFFF),
        ])

        for ax in range(3):
            pairs.append((0x00, (ax << CTRL_AXIS_SEL_SHIFT) | ctrl_en))
            pairs.append((REG_NOISE_SEED, 0xA5A5_1337 + ax * 0x1021 + int(abs(tier_cfg["bias_dph"][ax]) * 17)))
            bias_dps = tier_cfg["bias_dph"][ax] / 3600.0
            lo_gxy, hi_gxy = _to_s36(0.5 * (2.0 * p.angular_gain * bias_dps * DEG2RAD) / fs_hil, SMALL_COEFF_FRAC)
            pairs.append((0x8C, lo_gxy))
            pairs.append((0x90, hi_gxy))
            if w0_dps is not None:
                lo_c, hi_c = _to_s36(0.5 * (2.0 * p.angular_gain * float(w0_dps[ax]) * DEG2RAD) / fs_hil, SMALL_COEFF_FRAC)
                pairs.append((0x94, lo_c))
                pairs.append((0x98, hi_c))

        tcn_ovr_bit = CTRL_PL_TCN_TEMP_OVR if self.has_pl_tcn else 0
        if self.has_pl_tcn:
            dT_q8 = max(-32768, min(32767, int(round((self.thermal_temp_c - 25.0) * 256.0))))
            pairs.append((REG_CLQ_DECOUPLE_K, ((dT_q8 & 0xFFFF) << 16)))
        ctrl_triad_base = (
            CTRL_TRIAD_EN
            | CTRL_RUN
            | ctrl_en
            | (CTRL_PL_TCN_EN if self.cfg.get("tcn_comp", True) else 0)
            | tcn_ovr_bit
        )
        self._ctrl_triad_stream = ctrl_triad_base | CTRL_STREAM_RATE | (CTRL_CLQ_SLEW_FREEZE if slew_freeze_en else 0)
        if not init_mode:
            pairs.append((0x00, self._ctrl_triad_stream))

        if tier2 and hasattr(c, "reg_batch_write"):
            c.reg_batch_write(pairs)
        else:
            for off, val in pairs:
                c.reg_write(off, val)
        if not init_mode:
            self._readback_live_pl_regs()

    def _reset_r5f_ipc_nav(
        self,
        sc: str,
        p0: np.ndarray,
        v0: np.ndarray,
        R0: np.ndarray,
        f0: np.ndarray,
        tier_cfg: dict[str, Any],
    ) -> None:
        """Reset live Cortex-R5F SO(3) ESKF + INT8 AI-IMU over shared-DDR IPC mailbox."""
        if self.mock or self.client is None:
            self.r5f_ready = False
            return
        q_xyzw = Rotation.from_matrix(R0).as_quat()
        q_wxyz = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
        self.r5f_step_id += 1
        flags = IMU_CMD_FLAG_RESET | IMU_CMD_FLAG_AI_ADAPT | (IMU_CMD_FLAG_SPHERICAL if sc in ("bqm", "t38", "flight737") else 0)
        sig_a = max(float(tier_cfg.get("accel_noise_mps2", 0.05)), 0.02)
        sig_g = max(float(tier_cfg.get("arw_deg_sqrth", 0.01)) * DEG2RAD / 60.0, 1e-4)
        cmd = ImuNavCmd(
            step_id=self.r5f_step_id,
            flags=flags,
            dt_s=1.0 / float(self.truth.get("fs_hz", 100.0)),
            f_meas_mps2=(float(f0[0]), float(f0[1]), float(f0[2])),
            gnss_pos_m=(float(p0[0]), float(p0[1]), float(p0[2])),
            init_vel_mps=(float(v0[0]), float(v0[1]), float(v0[2])),
            init_quat=q_wxyz,
            sig_a_nom=sig_a,
            sig_g_nom=sig_g,
            sig_bg_rw=1e-5,
            bg0_std=0.005,
        )
        try:
            self.client.write_imu_cmd(cmd)
            time.sleep(0.004)
            mb = self.client.read_imu_nav(strict=True)
            self.r5f_ready = (mb.last_step_id == self.r5f_step_id)
        except Exception:
            self.r5f_ready = False

    def _step_r5f_ipc_nav(
        self,
        sc: str,
        dt: float,
        w_meas_rads: np.ndarray,
        f_meas_mps2: np.ndarray,
        gnss_pos: np.ndarray | None,
        v_odo_mps: float | None,
        alt_baro_m: float | None,
        zupt_hint: bool,
        p_true: np.ndarray,
        wait_for_ack: bool,
    ) -> dict[str, Any]:
        """Step live Cortex-R5F SO(3) ESKF + INT8 AI-IMU via CMD_IPC_WRITE / CMD_IPC_READ."""
        assert self.client is not None
        self.r5f_step_id += 1
        flags = IMU_CMD_FLAG_AI_ADAPT | (IMU_CMD_FLAG_SPHERICAL if sc == "bqm" else 0)
        if gnss_pos is not None:
            flags |= IMU_CMD_FLAG_GNSS_VALID
        if v_odo_mps is not None:
            flags |= IMU_CMD_FLAG_ODO_VALID
        if alt_baro_m is not None:
            flags |= IMU_CMD_FLAG_BARO_VALID
        if zupt_hint:
            flags |= IMU_CMD_FLAG_ZUPT_HINT

        cmd = ImuNavCmd(
            step_id=self.r5f_step_id,
            flags=flags,
            dt_s=float(dt),
            w_meas_rads=(float(w_meas_rads[0]), float(w_meas_rads[1]), float(w_meas_rads[2])),
            f_meas_mps2=(float(f_meas_mps2[0]), float(f_meas_mps2[1]), float(f_meas_mps2[2])),
            gnss_pos_m=(
                (float(gnss_pos[0]), float(gnss_pos[1]), float(gnss_pos[2]))
                if gnss_pos is not None
                else (0.0, 0.0, 0.0)
            ),
            v_odo_mps=float(v_odo_mps) if v_odo_mps is not None else 0.0,
            alt_baro_m=float(alt_baro_m) if alt_baro_m is not None else 0.0,
        )
        self.client.write_imu_cmd(cmd)
        # Pace IPC steps to >= 5 R5F 1 kHz ticks so time-sliced AI-IMU layers (L1..L4+head)
        # complete cleanly within the 1000 us real-time budget without burst catch-up.
        deadline = time.perf_counter() + (0.015 if wait_for_ack else 0.005)
        time.sleep(0.0045)
        mb = self.client.read_imu_nav(strict=True)
        while mb.last_step_id != self.r5f_step_id and time.perf_counter() < deadline:
            time.sleep(0.001)
            mb = self.client.read_imu_nav(strict=True)

        p_est = np.array(mb.pos_m, dtype=np.float64)
        q_wxyz = np.array(mb.quat, dtype=np.float64)
        qn = float(np.linalg.norm(q_wxyz))
        if qn < 1e-6:
            R_est = np.eye(3)
        else:
            q_wxyz /= qn
            R_est = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
        p_std = np.maximum(np.array(mb.pos_std_m, dtype=np.float64), 1e-4)
        dp = p_est - p_true
        nees_3d = float(np.sum((dp / p_std) ** 2))
        self.r5f_last_mb = {
            "eskf_us": int(mb.eskf_max_us),
            "ai_us": int(mb.ai_slice_max_us),
            "wcet_us": int(mb.loop_wcet_us),
            "p_zupt": round(float(mb.p_zupt), 3),
            "steps": int(mb.total_steps),
            "ai_evals": int(mb.ai_eval_count),
        }
        return {
            "p": p_est,
            "v": np.array(mb.vel_mps, dtype=np.float64),
            "R": R_est,
            "bg": np.array(mb.bg_rads, dtype=np.float64),
            "p_std": p_std,
            "q_mult": float(mb.q_acc_mult),
            "r_mult": float(mb.r_nhc_mult),
            "nees_3d": nees_3d,
        }

    def _build_r5f_ipc_cmd(
        self,
        sc: str,
        dt: float,
        w_meas_rads: np.ndarray,
        f_meas_mps2: np.ndarray,
        gnss_pos: np.ndarray | None,
        v_odo_mps: float | None,
        alt_baro_m: float | None,
        zupt_hint: bool,
    ) -> ImuNavCmd:
        self.r5f_step_id += 1
        flags = IMU_CMD_FLAG_AI_ADAPT | (IMU_CMD_FLAG_SPHERICAL if sc == "bqm" else 0)
        if gnss_pos is not None:
            flags |= IMU_CMD_FLAG_GNSS_VALID
        if v_odo_mps is not None:
            flags |= IMU_CMD_FLAG_ODO_VALID
        if alt_baro_m is not None:
            flags |= IMU_CMD_FLAG_BARO_VALID
        if zupt_hint:
            flags |= IMU_CMD_FLAG_ZUPT_HINT
        v_odo_scalar = (
            float(v_odo_mps[0]) if isinstance(v_odo_mps, np.ndarray) else (float(v_odo_mps) if v_odo_mps is not None else 0.0)
        )
        return ImuNavCmd(
            step_id=self.r5f_step_id,
            flags=flags,
            dt_s=float(dt),
            w_meas_rads=(float(w_meas_rads[0]), float(w_meas_rads[1]), float(w_meas_rads[2])),
            f_meas_mps2=(float(f_meas_mps2[0]), float(f_meas_mps2[1]), float(f_meas_mps2[2])),
            gnss_pos_m=(
                (float(gnss_pos[0]), float(gnss_pos[1]), float(gnss_pos[2]))
                if gnss_pos is not None
                else (0.0, 0.0, 0.0)
            ),
            v_odo_mps=v_odo_scalar,
            alt_baro_m=float(alt_baro_m) if alt_baro_m is not None else 0.0,
        )

    def _decode_r5f_mb_nav(self, mb: Any, p_true: np.ndarray) -> dict[str, Any]:
        p_est = np.array(mb.pos_m, dtype=np.float64)
        q_wxyz = np.array(mb.quat, dtype=np.float64)
        qn = float(np.linalg.norm(q_wxyz))
        if qn < 1e-6:
            R_est = np.eye(3)
        else:
            q_wxyz /= qn
            R_est = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
        p_std = np.maximum(np.array(mb.pos_std_m, dtype=np.float64), 1e-4)
        dp = p_est - p_true
        nees_3d = float(np.sum((dp / p_std) ** 2))
        self.r5f_last_mb = {
            "eskf_us": int(mb.eskf_max_us),
            "ai_us": int(mb.ai_slice_max_us),
            "wcet_us": int(mb.loop_wcet_us),
            "p_zupt": round(float(mb.p_zupt), 3),
            "steps": int(mb.total_steps),
            "ai_evals": int(mb.ai_eval_count),
        }
        return {
            "p": p_est,
            "v": np.array(mb.vel_mps, dtype=np.float64),
            "R": R_est,
            "bg": np.array(mb.bg_rads, dtype=np.float64),
            "p_std": p_std,
            "q_mult": float(mb.q_acc_mult),
            "r_mult": float(mb.r_nhc_mult),
            "nees_3d": nees_3d,
        }

    def _acquire_triad_rates(
        self,
        cfg: dict[str, Any],
        tier_cfg: dict[str, Any],
        w_cmd_dps: np.ndarray,
        f_norm_g: np.ndarray,
        fs_hz: float,
        warp: int,
    ) -> dict[str, Any]:
        """Execute one 3-axis MEMS DRG gyro chunk on live XCZU1CG silicon or calibrated mock."""
        cnt = len(w_cmd_dps)
        t_hw0 = time.perf_counter()
        hw_max_ftrt_x = (self.pl_clk_hz / max(self.turbo_div, 1)) / max(self._fs_hil_hz, 1.0)
        fast_fwd = False
        if self.mock or self.client is None:
            hw_res = self.mock_triad.step_chunk(
                w_cmd_dps,
                f_norm_g,
                fs_hz,
                tier_cfg,
                self.thermal_temp_c,
                cfg["tempco"],
                cfg["slew_freeze"],
                cfg["tcn_comp"],
                notch_2f0_en=cfg["notch_2f0"],
                boxcar_log2=cfg["boxcar_log2"],
            )
            w_meas_dps = hw_res["w_dps"]
            # Subtract the injected angular kick from truth comparison only if it was pure vibration disturbance?
            # No: keep w_cmd_dps as true angular rate seen by resonator, except external buzz is disturbance!
            clq_chunk = hw_res["clq"]
            sx_chunk = hw_res["sx"]
            hold_chunk = hw_res["hold"]
            pll_hz_chunk = hw_res["pll_hz"]
            tcn_mdph = hw_res["tcn_mdph"]
            status_hex = f"0x{0x0003000F | (0x10 if int(np.max(hold_chunk)) else 0):08X}"
        else:
            c = self.client
            p = self.p
            osr = self._osr
            fs_hw = self._fs_hw
            # Run 100% continuous un-subsampled FPGA silicon whenever warp <= hardware FTRT ceiling!
            fast_fwd = (warp > hw_max_ftrt_x * 1.05) and (cnt * osr > 48)
            if fast_fwd:
                # Live-silicon fast-forward burst only when requested warp exceeds physical FTRT ceiling
                n_hw = max(16, min(48, cnt))
                x_out = np.arange(cnt, dtype=np.float64)
                x_hw = np.linspace(0.0, max(cnt - 1, 0), n_hw, dtype=np.float64)
                w_hw_cmd = np.column_stack([np.interp(x_hw, x_out, w_cmd_dps[:, ax]) for ax in range(3)])
            else:
                n_hw = cnt * osr
                if osr > 1:
                    x_out = np.arange(cnt, dtype=np.float64)
                    x_hw = np.linspace(0.0, max(cnt - 1, 0), n_hw, dtype=np.float64)
                    w_hw_cmd = np.column_stack([np.interp(x_hw, x_out, w_cmd_dps[:, ax]) for ax in range(3)])
                else:
                    w_hw_cmd = w_cmd_dps

            # Apply live thermal shift + g-sensitivity shift atomically on PL silicon!
            df_t_hz = p.df_per_c_hz * (self.thermal_temp_c - 25.0)
            dg_mid = float(np.mean(f_norm_g)) - 1.0
            df_g_hz = (dg_mid * tier_cfg["g_sens_hz_per_g"]) if tier_cfg["sy_setpoint_frac"] != 0.0 else 0.0
            df_tot_hz = df_t_hz + df_g_hz
            if abs(df_tot_hz - self._last_df_hw) > 0.04:
                set_plant_g_shift_atomic(
                    c, p.f0_hz, df_tot_hz, split_hz=tier_cfg["split_hz"],
                    ctrl_val=CTRL_AXIS_BCAST | self._ctrl_triad_stream,
                    fs_hil_hz=self._fs_hil_hz,
                )
                k_deg_per_hz = 0.020
                phi_base_lsb = int(tier_cfg.get("drive_phi_base_lsb", 0))
                phi_t_lsb = int(round((-k_deg_per_hz * df_t_hz * DEG2RAD) * (1 << 22)))
                c.reg_write(REG_DRIVE_PHI_BASE, (phi_base_lsb + phi_t_lsb) & 0xFFFFFF)
                if self.has_pl_tcn:
                    dT_q8 = max(-32768, min(32767, int(round((self.thermal_temp_c - 25.0) * 256.0))))
                    c.reg_write(REG_CLQ_DECOUPLE_K, ((dT_q8 & 0xFFFF) << 16))
                self._last_df_hw = df_tot_hz

            tx_chunk = np.round(w_hw_cmd * self._cor_scale).astype(np.int64).astype(np.int32).astype("<u4").ravel()
            rx_raw = c.dma_stream(tx_chunk, n_hw * 24).reshape(n_hw, 3, 8)
            st_reg = int(c.reg_read(0xE4))
            status_hex = f"0x{st_reg:08X}"

            w_hw_out = np.zeros((n_hw, 3), dtype=np.float64)
            clq_hw = np.zeros((n_hw, 3), dtype=np.float64)
            sx_hw = np.zeros((n_hw, 3), dtype=np.float64)
            pll_hw = np.zeros(n_hw, dtype=np.float64)
            decim_now = max(1, int(round(self._fs_hil_hz / fs_hw)))
            eff_box_now = self._clamp_boxcar_log2(cfg["boxcar_log2"], decim_now)
            for ax in range(3):
                res_ax = decode_hw_frames(
                    rx_raw[:, ax, :], p, decim_hz=fs_hw, omega_true=w_hw_cmd[:, ax],
                    lpf_shift=self._lpf_shift, boxcar_log2=eff_box_now, fs_hil_hz=self._fs_hil_hz,
                )
                w_hw_out[:, ax] = res_ax.omega_ff_dps if cfg["slew_freeze"] else res_ax.omega_ftr_dps
                clq_hw[:, ax] = res_ax.clq_adj
                sx_hw[:, ax] = res_ax.sx
                if ax == 0:
                    pll_hw = res_ax.pll_adj_hz

            if fast_fwd:
                x_out = np.arange(cnt, dtype=np.float64)
                x_hw = np.linspace(0.0, max(cnt - 1, 0), n_hw, dtype=np.float64)
                res_hw = w_hw_out - w_hw_cmd
                # Interpolate live silicon residual onto full nav chunk (preserving bias & variance)
                w_meas_dps = w_cmd_dps + np.column_stack([np.interp(x_out, x_hw, res_hw[:, ax]) for ax in range(3)])
                clq_chunk = np.column_stack([np.interp(x_out, x_hw, clq_hw[:, ax]) for ax in range(3)])
                sx_chunk = np.column_stack([np.interp(x_out, x_hw, sx_hw[:, ax]) for ax in range(3)])
                pll_hz_chunk = np.interp(x_out, x_hw, pll_hw)
            elif osr > 1:
                w_meas_dps = w_hw_out.reshape(cnt, osr, 3).mean(axis=1)
                clq_chunk = clq_hw.reshape(cnt, osr, 3).mean(axis=1)
                sx_chunk = sx_hw.reshape(cnt, osr, 3).mean(axis=1)
                pll_hz_chunk = pll_hw.reshape(cnt, osr).mean(axis=1)
            else:
                w_meas_dps, clq_chunk, sx_chunk, pll_hz_chunk = w_hw_out, clq_hw, sx_hw, pll_hw

            hold_bit = 1 if (st_reg & 0x10) else 0
            hold_chunk = np.full(cnt, hold_bit, dtype=int)

            # Causal thermal-hysteresis feedforward driven by live PL PLL self-thermometry
            # When running on Stage 1 v5 silicon (0xF4[15:8]==0xA5), read live INT8 TCN output directly from PL 0xF0!
            temp_from_pll = 25.0 + float(np.mean(pll_hz_chunk)) / p.df_per_c_hz
            dT_live = temp_from_pll - self.last_temp_live
            self.last_temp_live = temp_from_pll
            self.hyst_state_live = 0.94 * self.hyst_state_live + 0.06 * (temp_from_pll - 25.0) + 0.15 * dT_live
            hyst_dps = (3.8 * self.hyst_state_live) / 3600.0
            if self.has_pl_tcn:
                try:
                    tcn_hw_mdph = float(_s32_from_u32(c.reg_read(REG_TCN_BIAS_MDPH)))
                    tcn_est_dps = (tcn_hw_mdph / 1000.0) / 3600.0 if cfg["tcn_comp"] else 0.0
                    tcn_mdph = tcn_hw_mdph if cfg["tcn_comp"] else 0.0
                except Exception:
                    tcn_est_dps = hyst_dps * 0.965 if cfg["tcn_comp"] else 0.0
                    tcn_mdph = float(tcn_est_dps * 3600.0 * 1000.0)
            else:
                tcn_est_dps = hyst_dps * 0.965 if cfg["tcn_comp"] else 0.0
                tcn_mdph = float(tcn_est_dps * 3600.0 * 1000.0)
            w_meas_dps = w_meas_dps + (hyst_dps - tcn_est_dps)

        hw_ms = (time.perf_counter() - t_hw0) * 1000.0
        return {
            "w_meas_dps": w_meas_dps,
            "clq_chunk": clq_chunk,
            "sx_chunk": sx_chunk,
            "hold_chunk": hold_chunk,
            "pll_hz_chunk": pll_hz_chunk,
            "tcn_mdph": tcn_mdph,
            "status_hex": status_hex,
            "hw_ms": hw_ms,
            "hw_max_ftrt_x": hw_max_ftrt_x,
            "fast_fwd": fast_fwd,
        }
