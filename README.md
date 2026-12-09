# ZUBoard 1CG DSP & Control Lab

A modular, post-MATLAB FPGA SoC engineering platform for the **Avnet ZUBoard 1CG** (AMD Zynq UltraScale+ `XCZU1CG`) built on **Linux + Vivado/Vitis 2024.2 + SystemVerilog + `cocotb`/Verilator + Python**.

See [docs/PLAN.md](docs/PLAN.md) for the complete Stage 0 → Stage 4 roadmap (Reusable Shell → MEMS Vibratory Gyroscope HIL → Radar/RF DSP + Tracking → Real IMU Sensor Fusion & Gimbal Control → kHz Underwater Sonar & Multipath Mitigation), [docs/FPGA_GETTING_STARTED.md](docs/FPGA_GETTING_STARTED.md) for the primary-source-verified ZUBoard 1CG architecture & build handbook, [docs/COCOTB_REPORT.md](docs/COCOTB_REPORT.md) for our `cocotb` + Verilator verification architecture & benchmarks, and [docs/STAGE1_HANDOFF.md](docs/STAGE1_HANDOFF.md) for Stage 1 silicon sign-off.

---

## Interactive Study Notes & Live Silicon Reports

All engineering explainers, interactive browser simulators, hardware bring-up postmortems, and live ZUBoard 1CG plots are hosted live on **GitHub Pages**:

👉 **[Browse All Study Notes (Mobile-Friendly Index)](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/)**

| Topic | Live Interactive Page | Source |
|---|---|---|
| **▶ Watch: Shipped Stage 1 Video (`15:03` · `v2.0`)** | [12-Chapter 3Blue1Brown-Style Overview + Highlight Reel](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/gyro_land_video.html) | [studies/gyro_land_video.html](studies/gyro_land_video.html) · [Release v2.0](https://github.com/gheorgheorghe/zub1cg-dsp-lab/releases/tag/v2.0-gyro-land-shipped) |
| **Start Here — Gyro-Land Master Summary** | [Stage 0 & Stage 1 Shipped Executive Summary](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/gyro_land_summary.html) | [studies/gyro_land_summary.html](studies/gyro_land_summary.html) |
| **200 MHz 3-Axis Triad & 7/7 HIL Oracles** | [18.69× RT Silicon CSVs, 7-Decade ADEV & Pleiades M45 MCI](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/hil_imu_ins_startracker.html) | [studies/hil_imu_ins_startracker.html](studies/hil_imu_ins_startracker.html) |
| **Gate 1 Cortex-R5F SelfCal + INT8 TCN** | [3-Iter Gauss-Newton, 126.6 dB LMS & 346–385 µs Sliced TCN](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/r5f_autonomous_selfcal_gn.html) | [studies/r5f_autonomous_selfcal_gn.html](studies/r5f_autonomous_selfcal_gn.html) |
| **Interactive DRG Gauss-Newton Tuner** | [BT1/BT2/BX1/BX2 Cost Funnel & Live LM Convergence](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/drg_gauss_newton_tuning.html) | [studies/drg_gauss_newton_tuning.html](studies/drg_gauss_newton_tuning.html) |
| **Stage 2 Radar SoC Sign-Off & INT8 Split-KalmanNet** | [256×64 II=1 R2SDF + CA-CFAR + R5F INT8 Tracker (200 MHz / 217.37 MHz Fmax, 81.92 µs/CPI) + Phase 2B AI+Radar Coexistence](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/stage2_radar_soc_study.html) | [studies/stage2_radar_soc_study.html](studies/stage2_radar_soc_study.html) |
| **Stage 2 Radar RTL Pipeline (RDM + CA-CFAR)** | [SystemVerilog 2D FFT, BRAM Corner-Turn & 2D CA-CFAR](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/stage2_radar_rdm_cfar_rtl.html) | [studies/stage2_radar_rdm_cfar_rtl.html](studies/stage2_radar_rdm_cfar_rtl.html) |
| **Stage 4 kHz Sonar & Multipath Mitigation** | [Snell Eigenrays, CIR/Delay-Doppler, HFM vs. LFM & Sparse Q1.15 IPNLMS-DFE](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/stage4_sonar_multipath_study.html) | [studies/stage4_sonar_multipath_study.html](studies/stage4_sonar_multipath_study.html) · [model/sonar_multipath_model.py](model/sonar_multipath_model.py) |
| **Stage 4b Surface-to-Submarine 6 kHz Link** | [350 m Shelf Thermocline Shadow Zone, Depth×Range Link Margin & Closed-Loop RTL](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/stage4_surface_to_sub_study.html) | [studies/stage4_surface_to_sub_study.html](studies/stage4_surface_to_sub_study.html) · [sim/test_sonar_dfe_closed_loop.py](sim/test_sonar_dfe_closed_loop.py) |
| **Stage 4c Real-Ocean WATERMARK + MBARI** | [Norway NOF1 & Hawaii KAU1/KAU2 At-Sea CIRs + Real MBARI Noise & OS-CFAR](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/stage4_watermark_real_data.html) | [studies/stage4_watermark_real_data.html](studies/stage4_watermark_real_data.html) · [model/sonar_watermark_real_bench.py](model/sonar_watermark_real_bench.py) |
| **CVG Crash Course (Newcomer Primer)** | [2D Wineglass Physics, DX/DY/SX/SY & ADEV Intuition](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/cvg_crash_course.html) | [studies/cvg_crash_course.html](studies/cvg_crash_course.html) |
| **64-Probe Cloverleaf Mode Pinning** | [64-ADC Die Station: Cloverleaf Ring-Up & Fab Pinning](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/cloverleaf_64probe_pinning.html) | [studies/cloverleaf_64probe_pinning.html](studies/cloverleaf_64probe_pinning.html) |
| **Live Silicon Results (v1 → v2 High-Q)** | [Fixed-Point Rounding, High-Q v2 & +30 °C Thermal Ramp](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/fpga_fixed_point_vs_float64.html) | [studies/fpga_fixed_point_vs_float64.html](studies/fpga_fixed_point_vs_float64.html) |
| **Nav-Grade MEMS DRG Hurdles** | [Why Si DRGs Stall at 0.2 °/hr + Interactive ADEV Lab](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/nav_grade_drg_hurdles.html) | [studies/nav_grade_drg_hurdles.html](studies/nav_grade_drg_hurdles.html) |
| **Improving Silicon DRGs (Beyond Quartz)** | [Beating TED Geometrically + Interactive Zener Q(f₀, b) Lab](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/silicon_drg_improvement_paths.html) | [studies/silicon_drg_improvement_paths.html](studies/silicon_drg_improvement_paths.html) |
| **Electrode & Pin Allocation Trades** | [More Contact Points & Sense vs. Drive Pin Trades](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/drg_electrode_pin_trades.html) | [studies/drg_electrode_pin_trades.html](studies/drg_electrode_pin_trades.html) |
| **Differential Electrode Pairs** | [Push-Pull Sensing/Actuation, Gap Mismatch & 4-Quad Shock](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/differential_electrode_pairs.html) | [studies/differential_electrode_pairs.html](studies/differential_electrode_pairs.html) |
| **Ringdown, Q-Fit & 100V Tuning Demo** | [Interactive Ringdown Q-Fit Bench + g-Sens & Realism Drivers](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/ringdown_qfit_and_bias_realism.html) | [studies/ringdown_qfit_and_bias_realism.html](studies/ringdown_qfit_and_bias_realism.html) |
| **Advanced CVG Physics** | [Electrostatic Softening, Duffing Overdrive & Whole-Angle HRG](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/advanced_gyro_physics.html) | [studies/advanced_gyro_physics.html](studies/advanced_gyro_physics.html) |
| **Control Theory (Interactive Lab)** | [Wait: PI, but no D? (Demodulation + Feedforward)](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/pi_vs_pid_cvg_explainer.html) | [studies/pi_vs_pid_cvg_explainer.html](studies/pi_vs_pid_cvg_explainer.html) |
| **MEMS Physics & Vacuum Packaging** | [100+ °/s Quadrature & Gold Getter Vacuum Packages](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/drg_quadrature_and_vacuum_explainer.html) | [studies/drg_quadrature_and_vacuum_explainer.html](studies/drg_quadrature_and_vacuum_explainer.html) |
| **ADEV Comparison Chart** | [Silicon vs. Quartz DRG vs. Micro-HRG vs. Space HRG](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/adev_presets_comparison.png) | [studies/adev_presets_comparison.png](studies/adev_presets_comparison.png) |
| **Bring-Up Postmortem · Bug #01** | [A53 / R5F LPDDR4 Memory Collision & Fix](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/bugs/bug01_a53_r5f_ddr_collision.html) | [studies/bugs/bug01_a53_r5f_ddr_collision.html](studies/bugs/bug01_a53_r5f_ddr_collision.html) |
| **Bring-Up Postmortem · Bug #02** | [KSZ9131RNX PHY & RGMII TXC 2 ns DLL Bypass](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/bugs/bug02_ksz9131_rgmii_txc_dll.html) | [studies/bugs/bug02_ksz9131_rgmii_txc_dll.html](studies/bugs/bug02_ksz9131_rgmii_txc_dll.html) |
| **Bring-Up Postmortem · Bug #03** | [36-Bit Split-Register Zero-Crossing Tear (0x94 / 0x98)](https://gheorgheorghe.github.io/zub1cg-dsp-lab/studies/bugs/bug03_36bit_split_reg_tear.html) | [studies/bugs/bug03_36bit_split_reg_tear.html](studies/bugs/bug03_36bit_split_reg_tear.html) |

---

## Quick Start (Linux)

### 1. Install Open-Source RTL Simulation & Python Tools
```bash
# Ubuntu / Debian example
sudo apt update && sudo apt install -y verilator gtkwave python3-venv python3-pip build-essential

# Create Python environment with cocotb + scientific stack
make venv
```

### 2. Run Stage 0 RTL Verification (`cocotb` + Verilator)
```bash
# Runs sv_nco_cordic and stage0_dsp_slot testbenches (verifies >90 dBc SFDR & AXI-Stream framing)
make sim
```

### 3. Build the ZUBoard 1CG Bitstream & `.xsa` (Vivado 2024.2)
1. Source Vivado 2024.2:
   ```bash
   source /tools/Xilinx/Vivado/2024.2/settings64.sh
   ```
2. Install Avnet `zub1cg` board files (choose one):
   - **GUI:** Vivado → *Tools → Vivado Store → Boards* → install **Avnet ZUBoard 1CG**.
   - **CLI / Reproducible:**
     ```bash
     git clone --branch 2024.2 --depth 1 https://github.com/Xilinx/XilinxBoardStore.git ../XilinxBoardStore
     export BOARD_REPO=../XilinxBoardStore/boards/Avnet/zub1cg
     ```
3. Run the Tcl build:
   ```bash
   make bit
   # Outputs: hw/build/zub1cg_stage0.xsa + timing & utilization reports
   ```

### 4. Build Firmware in Vitis Unified IDE 2024.2
1. Launch Vitis 2024.2, create a **Platform Component** from `hw/build/zub1cg_stage0.xsa`.
2. Add two application domains:
   - `a53_net_bridge` (Cortex-A53 `standalone` + `lwip220` library enabled) using `sw/a53_net_bridge/src/main.c`.
   - `r5f_realtime` (Cortex-R5F `standalone`) using `sw/r5f_realtime/src/main.c`.
3. Boot the board over JTAG/SD, connect Gigabit Ethernet (`192.168.1.10`), and run the host client:
   ```bash
   # Test host client offline first (mock mode, no board required):
   .venv/bin/python host/zuboard_client.py --mock --freq-hz 16000 --samples 2048

   # Run against live ZUBoard 1CG over GbE:
   .venv/bin/python host/zuboard_client.py --host 192.168.1.10 --freq-hz 16000 --samples 2048
   ```

### 5. Stage 2 Radar SoC (256×64 RDM + 2D CA-CFAR + R5F INT8 Split-KalmanNet)

Verified end-to-end on `XCZU1CG` (`Vivado 2024.2`: `200 MHz` PL closure, `217.37 MHz` effective $F_{\max}$, `+0.400 ns` WNS, `81.92 µs/CPI`, `14,451` LUTs, `42` DSP48E2, `42.0` BRAM36K, `1` MMCM, `0` errors / `0` critical warnings; `Vitis 2024.2`: zero-float C99 `INT8 Split-KalmanNet` on Cortex-R5F + `lwip220` UDP bridge on Cortex-A53).

**Phase 2B Single-Bitstream AI+Radar Coexistence (`PROJECT=stage2_radar_ai`):** Co-hosts the full `256×64` Radar DSP pipeline and the INT8 `(2+1)D` Neural Track-Before-Detect HLS core (`U=16`) in one `XCZU1CG` bitstream (`100 MHz`, `+1.433 ns` WNS, `116.72 MHz` $F_{\max}$, `25,433` LUTs `67.93%`, `113/216` DSP `52.31%`, `75.5/108` BRAM36K `69.91%`, `1.605 W`, `0` errors / `0` critical warnings).

```bash
# 1. Verilator lint + bit-exact Python radar golden model + cocotb RTL regression
make lint
make test-radar-model
make sim-radar
make sim-radar-echo
make sim-radar-axis

# 2. Build Stage 2 Radar (200 MHz) or Phase 2B AI+Radar Coexistence (100 MHz) bitstream/.xsa & Vitis ELFs
make bit PROJECT=stage2_radar
make bit PROJECT=stage2_radar_ai PL_CLK_MHZ=100
make sw PROJECT=stage2_radar

# 3. Host verification, interactive PPI GUI & full study/metrics runner (offline --mock)
.venv/bin/pytest -v host/test_stage2_host.py
.venv/bin/python host/radar_ppi_gui.py --mock
.venv/bin/python host/run_stage2_radar_hw.py --mock
```
