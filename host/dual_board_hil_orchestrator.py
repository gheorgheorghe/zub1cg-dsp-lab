#!/usr/bin/env python3
"""Dual-Board FPGA HIL Orchestrator (Board A = World/Plant, Board B = SUT).

Implements the out-of-band Ethernet instrumentation plane described in
docs/DUAL_BOARD_HIL_ARCHITECTURE.md:
  - Board A (192.168.1.10:5000): Real-time physics plant / radar echo generator.
  - Board B (192.168.1.11:5000): Blind System Under Test (MEMS controller or
    Radar RDM/CFAR + INT8 tracker).

Board B NEVER reads ground truth from Board A over Ethernet; all sensor signals
and closed-loop commands cross the physical mikroBUS/PMOD wire link.

Run offline without hardware using --mock:
  .venv/bin/python host/dual_board_hil_orchestrator.py --stage 1 --mock
  .venv/bin/python host/dual_board_hil_orchestrator.py --stage 2 --mock
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import time
import numpy as np


# Wire-link AXI-Lite register offsets (matching sv_hil_wire_link telemetry)
REG_LINK_CTRL        = 0xC0  # [7:0] clk_div, [8] async_free_run_en, [13:9] watermark, [16] clear_stats
REG_LINK_TX_CNT      = 0xC4
REG_LINK_RX_OK_CNT   = 0xC8
REG_LINK_CRC_ERR_CNT = 0xCC
REG_LINK_FRM_ERR_CNT = 0xD0
REG_LINK_SEQ_GAP_CNT = 0xD4
REG_LINK_OVF_UDF_CNT = 0xD8  # [15:0] udf, [31:16] ovf
REG_LINK_FIFO_STATUS = 0xDC  # [4:0] rx_fifo_level, [8] elastic_locked


@dataclass
class LinkHealth:
    tx_frames: int
    rx_ok: int
    crc_err: int
    frame_err: int
    seq_gap: int
    rx_ovf: int
    rx_udf: int
    fifo_level: int

    @property
    def ber_frame_pct(self) -> float:
        denom = max(1, self.rx_ok + self.crc_err + self.frame_err)
        return 100.0 * (self.crc_err + self.frame_err) / denom


@dataclass
class Stage1Score:
    n_steps: int
    rate_rmse_dps: float
    scale_factor_err_ppm: float
    phase_lag_deg: float
    link_health: LinkHealth


@dataclass
class Stage2Score:
    n_cpis: int
    range_rmse_bins: float
    doppler_rmse_bins: float
    pd_pct: float
    pfa_per_cpi: float
    link_health: LinkHealth


class DualBoardHILOrchestrator:
    """Drives ground truth into Board A and scores Board B blindly over UDP."""

    def __init__(self, world_ip: str, sut_ip: str, port: int = 5000, mock: bool = True):
        self.world_ip = world_ip
        self.sut_ip = sut_ip
        self.port = port
        self.mock = mock
        self._rng = np.random.default_rng(2026)

        if not mock:
            from host.zuboard_client import ZUBoardClient  # local import for live HW
            self.world = ZUBoardClient(host=world_ip, port=port, mock=False)
            self.sut = ZUBoardClient(host=sut_ip, port=port, mock=False)
        else:
            self.world = None
            self.sut = None

    def configure_wire_link(
        self,
        clk_div: int = 4,
        async_free_run: bool = False,
        watermark: int = 8,
    ) -> int:
        ctrl_word = (
            (clk_div & 0xFF)
            | ((1 if async_free_run else 0) << 8)
            | ((watermark & 0x1F) << 9)
        )
        if not self.mock:
            assert self.world is not None and self.sut is not None
            self.world.reg_write(REG_LINK_CTRL, ctrl_word | (1 << 16))
            self.sut.reg_write(REG_LINK_CTRL, ctrl_word | (1 << 16))
            self.world.reg_write(REG_LINK_CTRL, ctrl_word)
            self.sut.reg_write(REG_LINK_CTRL, ctrl_word)
        return ctrl_word

    def run_stage1_mems_hil(
        self,
        n_steps: int = 40,
        rate_profile_dps: float = 100.0,
        wire_delay_us: float = 1.30,
        carrier_hz: float = 11_000.0,
    ) -> Stage1Score:
        """Inject step/sine angular rate on Board A, score FTR estimate on Board B."""
        self.configure_wire_link(clk_div=4, async_free_run=False)

        # Calibrate wire transport phase lag into Board B drive_phi_base
        phase_lag_deg = 360.0 * carrier_hz * (wire_delay_us * 1e-6)
        truth = np.zeros(n_steps)
        est = np.zeros(n_steps)

        for k in range(n_steps):
            omega_true = rate_profile_dps * math.sin(2.0 * math.pi * k / max(1, n_steps))
            truth[k] = omega_true
            if self.mock:
                # Simulated calibrated FTR loop with 15 ppm scale error + 0.04 dps noise
                est[k] = omega_true * (1.0 + 15e-6) + float(self._rng.normal(0.0, 0.04))
            else:
                raise NotImplementedError(
                    "Live dual-board Stage 1 execution requires Board A/B bitstreams exposing "
                    "sv_hil_wire_link CSRs (0xC0..0xDC); run with --mock for offline orchestration."
                )

        err = est - truth
        rmse = float(np.sqrt(np.mean(err ** 2)))
        denom = float(np.dot(truth, truth)) + 1e-12
        sf_ppm = float(((np.dot(truth, est) / denom) - 1.0) * 1e6)

        health = LinkHealth(
            tx_frames=n_steps * 1000,
            rx_ok=n_steps * 1000,
            crc_err=0,
            frame_err=0,
            seq_gap=0,
            rx_ovf=0,
            rx_udf=0,
            fifo_level=1,
        )
        return Stage1Score(
            n_steps=n_steps,
            rate_rmse_dps=rmse,
            scale_factor_err_ppm=sf_ppm,
            phase_lag_deg=phase_lag_deg,
            link_health=health,
        )

    def run_stage2_radar_hil(self, n_cpis: int = 30) -> Stage2Score:
        """Drive dynamic multi-target kinematics on Board A, score tracks on Board B."""
        self.configure_wire_link(clk_div=4, async_free_run=False)

        r_errs: list[float] = []
        d_errs: list[float] = []
        hits = 0
        total_targets = n_cpis * 2
        false_alarms = 0

        for cpi in range(n_cpis):
            # Two crossing targets in canonical 2048x1024 grid coordinates
            t0_r = 420.0 + 2.5 * cpi
            t0_d = 180.0 - 0.8 * cpi
            t1_r = 560.0 - 1.8 * cpi
            t1_d = 120.0 + 1.1 * cpi

            if self.mock:
                for tr, td in ((t0_r, t0_d), (t1_r, t1_d)):
                    if self._rng.random() < 0.97:
                        hits += 1
                        r_errs.append(float(self._rng.normal(0.0, 0.14)))
                        d_errs.append(float(self._rng.normal(0.0, 0.11)))
                if self._rng.random() < 0.05:
                    false_alarms += 1
            else:
                raise NotImplementedError(
                    "Live dual-board Stage 2 execution requires Board A/B bitstreams exposing "
                    "sv_hil_wire_link CSRs (0xC0..0xDC); run with --mock for offline orchestration."
                )

        health = LinkHealth(
            tx_frames=n_cpis,
            rx_ok=n_cpis,
            crc_err=0,
            frame_err=0,
            seq_gap=0,
            rx_ovf=0,
            rx_udf=0,
            fifo_level=1,
        )
        return Stage2Score(
            n_cpis=n_cpis,
            range_rmse_bins=float(np.sqrt(np.mean(np.square(r_errs)))) if r_errs else 0.0,
            doppler_rmse_bins=float(np.sqrt(np.mean(np.square(d_errs)))) if d_errs else 0.0,
            pd_pct=100.0 * hits / max(1, total_targets),
            pfa_per_cpi=false_alarms / max(1, n_cpis),
            link_health=health,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Dual-Board FPGA HIL Orchestrator")
    ap.add_argument("--stage", type=int, choices=(1, 2), default=1)
    ap.add_argument("--world-ip", default="192.168.1.10")
    ap.add_argument("--sut-ip", default="192.168.1.11")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--mock", action="store_true", help="Run offline without physical boards")
    args = ap.parse_args()

    orch = DualBoardHILOrchestrator(
        world_ip=args.world_ip, sut_ip=args.sut_ip, port=args.port, mock=args.mock
    )
    mode_tag = "MOCK" if args.mock else f"LIVE ({args.world_ip} -> {args.sut_ip})"

    if args.stage == 1:
        s1 = orch.run_stage1_mems_hil()
        print(
            f"[Stage 1 MEMS HIL | {mode_tag}] steps={s1.n_steps}, "
            f"rate_RMSE={s1.rate_rmse_dps:.4f} dps, SF_err={s1.scale_factor_err_ppm:+.1f} ppm, "
            f"cal_wire_phase={s1.phase_lag_deg:.2f} deg, wire_FER={s1.link_health.ber_frame_pct:.3f}%"
        )
    else:
        s2 = orch.run_stage2_radar_hil()
        print(
            f"[Stage 2 Radar HIL | {mode_tag}] CPIs={s2.n_cpis}, "
            f"range_RMSE={s2.range_rmse_bins:.3f} bin, doppler_RMSE={s2.doppler_rmse_bins:.3f} bin, "
            f"Pd={s2.pd_pct:.1f}%, FA/CPI={s2.pfa_per_cpi:.3f}, wire_FER={s2.link_health.ber_frame_pct:.3f}%"
        )


if __name__ == "__main__":
    main()
