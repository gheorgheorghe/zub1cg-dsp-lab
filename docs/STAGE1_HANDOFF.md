# Stage 1 (Gyro-Land) Complete Sign-Off & Session Handoff

**Last Updated:** 2026-11-30 (`main` commit `728c941` + this handoff)  
**Board:** Avnet ZUBoard 1CG (`XCZU1CG-1SBVA484E`, IP `192.168.1.10:5000` UDP via `enx0050b6272d04` / `192.168.1.100`, `0.34 ms` RTT)  
**GitHub Pages Hub:** `https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/`  
**Stage 1 Status:** **COMPLETE & VERIFIED ON LIVE SILICON (`VERSION = 0x5A550104`). Ready to transition to Stage 2 (RF / Radar DSP).**

---

## 1. Stage 1 v4 Hardware & Firmware Sign-Off (`VERSION = 0x5A550104`)

- **Timing Closure (Vivado 2024.2):** `WNS = +1.563 ns`, `WHS = +0.010 ns`, `WPWS = +3.500 ns` (`0 / 40,743` failing endpoints).
- **XCZU1CG Utilization:** `11,514 / 37,440` CLB LUTs (`30.75%`), `12,101 / 74,880` FFs (`16.16%`), `53 / 216` DSP48E2 (`24.54%`), `3 / 108` BRAM (`2.78%`).
- **Key Stage 1 v4 RTL Features (`rtl/mems_hil/mems_ctrl_top.sv` & `mems_hil_axis_wrap.sv`):**
  - `0xB0` (`DRIVE_PHI_BASE`, `Q1.22` rad) + `0xB4` (`DRIVE_PHI_FREQCO`, `k_F`): 2-stage pipelined `RotateDrive2` phase compensation.
  - `0xB8` (`SLEW_SX_THRESH`, `Q2.22`) + `0xBC` (`CLQ_DECOUPLE_K`, `Q2.14`) + `CTRL[11]` (`clq_slew_freeze_en`) + `STATUS[4]` (`clq_slew_hold`): 2-stage pipelined `Δω·SX` decoupling + Schmitt-trigger Slew-Aware `CLQ` Freeze (`2048`-tick / `~2 ms` hysteresis holdoff).
  - `CTRL[9]` (`mode_swap`): Hardware Mode-Reversal; `0x04[31:24]` (`TICK_DIV = 58`): Turbo `1.724×` real-time (`9.2×` faster than `1 MHz` Python float64, `~4,400×` faster than Verilator RTL).
- **Live Silicon Benchmark (`host/run_v4_selfcal_fpga_demo.py`, `studies/fpga_v4_selfcal_demos.json`, `mock: false`):**
  1. Hardware `DRIVE_PHI_TEMPCO` (`+30 °C` ramp): `0.4134 → 0.0057 dps` (**`72.5×` suppression**).
  2. Hardware Schmitt Slew-Aware `CLQ` Freeze (`+250 dps` kick): `CLQ` jump `0.52519 → 0.00000` (`STATUS = 0x0001001F`).
  3. `SX_ref` Sine Dither vs. Hardware Mode-Reversal: `CLQ` RMS `0.12287 → 0.00208` (**`59.1×` quieter**), Rate `+49.985 dps` (`0.03%` err).
  4. Live Turbo 3-Slope ADEV Bathtub (`120 s` gyro soak, `0xA4 = (150<<16)|400`, `0xAC = 45000`): `-1/2` ARW → **`79.88 dph @ τ = 1.53 s`** BI floor → **`247.78 dph @ τ = 30.0 s`** (`3.10×` `+1/2` RRW right-wall turn-up).

---

## 2. Live 6-DOF HIL IMU Benchmark & 4 Independent Oracles (`studies/hil_imu_ins_startracker.html`)

- **Generator & Verifier:** `host/generate_hil_imu_csvs.py` + `model/verify_hil_imu_missions.py` → 9 live-silicon EuRoC CSV datasets in `studies/hil_datasets/` (`walk`, `st_vib`, `st_quiet` × `consumer_mems`, `tactical_uncal_130`, `stage1_v4_selfcal`).
- **4/4 Independent Oracles Passed:**
  1. **Zero-Error `SO(3) × ℝ³` Closure:** `1.13e-11 m`, `1.17e-13 °`.
  2. **`84.4-min` WGS-84 Schuler Invariant:** `T = 84.45 min`, `0.000000%` RMS vs. closed form `R_E·b_g·(t − sin(ω_s t)/ω_s)`.
  3. **Pedestrian `30 s` INS + 15-State ZUPT ES-EKF:** Open-loop `124.28 m → 11.86 m` (**`10.5×` SelfCal gain**); ZUPT EKF `1.29 m` closure on `80 m` loop.
  4. **64-Frame MCI Star-Tracker + Coarse-to-Fine `SO(3)` LM `q_{I→C}` Calibration:** Recovered `q_{I→C}` from `5.5°` init to `[5.24°, -7.82°, 14.13°]` vs `[5.0°, -8.0°, 14.0°]` (`0.34°`); Vibration SelfCal **`6.95×` SNR (`FWHM = 1.71 px`, `0.05 px` centroid)**; Quiet Hold Uncal `130 dph` reproduced **`6.15 px` smear** vs. SelfCal **`8.84×` SNR (`1.54 px` FWHM)**.

---

## 3. Published Interactive Studies & Media (`studies/index.html` — 20 Pages)

- **3Blue1Brown-Style Summary Video (`14:55`, `1080p`, 233 English CC cues):**
  - Watch Page: `studies/gyro_land_video.html` (`studies/gyro_land_subtitles.vtt`)
  - GitHub Release MP4 + SRT CDN: `https://github.com/gheorgheorghe/zub1cg-dsp-lab/releases/tag/v1.0-gyro-land`
  - Reproducible Python pipeline: `video/` (`narration_script.py`, `gfx3b1b.py`, `scenes_ch1_to_ch5.py`, `scenes_ch6_to_ch9.py`, `render_3b1b_gyro_land.py`, `generate_subtitles.py`).
- **Key Recent Studies:**
  - `studies/gyro_land_summary.html` — Master executive summary (all plots ported to interactive Plotly, including Stage 1 v3 & v4 live silicon captures).
  - `studies/selfcal_tob_temp_dynamics.html` — 4-pillar ODE SelfCal study + Beginner Glossary (`#glossary`) + Exact Fix 1A–3C Control-Code Spec (`#fix-spec`).
  - `studies/drg_bt_sweep_sign_paradox_postmortem.html` — Anonymized technical postmortem (3-pillar scorecard, 2×2 BT-Sweep Sign Paradox proof, `CLQAdv`/`DITHER_DEMOD_PHASE` deconvolution, Mystery #2 Turn-On Mode-Angle Singularity + `1/Q` observer jitter).
  - `studies/drg_gauss_newton_tuning.html` — Live browser Gauss-Newton / LM electrostatic DRG tuner (`BT1/BT2/BX1/BX2`, finite-difference Jacobian probing, dual-mode Lorentzian merging).
  - `studies/hil_imu_ins_startracker.html` — Interactive 3D trajectory, 3D Camera-to-IMU mounting-plate alignment, 64-frame MCI star-field explorer, and downloadable real-silicon EuRoC CSVs.

---

## 4. Critical Hardware Gotchas Discovered (Do Not Regress!)

1. **36-bit Split-Register Zero-Crossing Tear (`0x94`/`0x98`, `0x54..0x70` — see `studies/bugs/bug03_36bit_split_reg_tear.html`):** Writing `lo` and `hi` of a 36-bit signed register over AXI-Lite across a sign change tears the value to `±2^32` (`±139,882 dps`) for `~0.34 ms` (~586 Turbo ticks). Always use `set_rate_dps_atomic` (pause `CTRL[0] = 0` when `hi` changes, write `lo` + `hi`, re-enable `CTRL[0] = 1` — dropping live `st_vib` RMS from `49,037 dps` to `0.229 dps`).
2. **Startup Settle Before `CTRL[11]`:** Let `CLQ` lock onto initial quadrature (`~80 ms`) before asserting `CTRL_CLQ_SLEW_FREEZE`, otherwise startup `SX` latches freeze prematurely.
3. **Public Portfolio Hygiene:** Keep all public GitHub Pages reports strictly anonymized (zero personal names, company names, or workplace/HR context).
4. **Boot Command:** `source /tools/Xilinx/Vitis/2024.2/settings64.sh && make -C /gemini/zub1cg-dsp-lab boot` (wait ~2 s after boot for KSZ9131 GigE autonegotiation before UDP).

---

## 5. Next Up: Stage 2 — RF & Radar DSP (`docs/PLAN.md`)

Start a fresh conversation and reference `docs/STAGE1_HANDOFF.md` + `docs/PLAN.md` to kick off **Stage 2 (FMCW / Pulse-Doppler LFM matched filter, Range-Doppler Map, 2D CA/OS-CFAR, and monopulse DSP on `XCZU1CG` — bridging directly into `/gemini/vibes/radar_sim` and `/gemini/tracking_harness`)**!
