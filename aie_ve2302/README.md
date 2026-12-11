# XCVE2302 AIE-ML `cint32` 2D Radar FFT Prototype & Software Emulator

Pre-purchase architecture, bit-exact `cint32 × cint16` verification, and cycle/tile/MemTile sizing prototype targeting the **AMD Versal AI Edge `XCVE2302`** (`AES-VE2302-DK-G` / `TE0950`: 34 AIE-ML compute tiles, 17 MemTiles = 8.5 MB SRAM, 1.0–1.25 GHz).

## Provenance Transparency

This host currently has `/tools/Xilinx/Vitis/2024.2` installed for **Vitis Embedded + Vitis HLS (Zynq/UltraScale+)** only — without `aietools` (`aiecompiler` / `x86simulator` / `aiesimulator`) or Versal device files. Every benchmark artifact therefore carries explicit provenance tags:

- **`SOFTWARE_EMULATED_BIT_EXACT`** — Compiled C++17 (`g++ -O3 -std=c++17`) bit-exact AIE-ML `cint32` data × `cint16` twiddle mixed-radix-2/4 DIT FFT (`cacc64`, `rnd_sym_inf`, `TP_SAT=1`, Q1.30 `-92 dB` Blackman-Harris window, MemTile 2D corner-turn) executed on synthetic DR stress signals and real Torrance `8°` urban clutter.
- **`AM020_UG1295_CYCLE_MODEL`** — Analytical cycle, throughput, compute-tile, and MemTile SRAM model grounded in AMD `AM020` (AIE-ML Architecture Manual), `DS957` (Versal AI Edge Series Data Sheet), and `UG1295` (Vitis DSPLib `fft_ifft_dit_1ch_graph` & `fft_window_graph`).
- **`MEASURED_ZUBOARD_1CG_SILICON`** — Measured Vivado 2024.2 post-route ZUBoard 1CG (`xczu1cg-sbva484-1-e`, 200 MHz, `81.92 µs` for `256×64`) from `studies/stage2_radar_vivado_summary.json`.

## Quick Start (Runs Immediately Locally)

```bash
cd /gemini/zub1cg-dsp-lab/aie_ve2302
make emu       # Compiles build/libaieml_cint32_emu.so + build/aieml_cint32_emu_cli
make test      # Runs pytest bit-exact & resource-model verification
make report    # Regenerates studies/ve2302_aieml_cint32_fft_study.html & metrics JSON
```

## Enabling Real Vitis `aiecompiler` / `aiesimulator` (1-Step Prerequisite)

1. Launch Xilinx Information Center (`xic` → *Add Design Tools or Devices* for Vitis 2024.2) and add:
   - **Vitis → AI Engine Tools** (`aietools`)
   - **Devices → Versal AI Edge Series (`XCVE2302`)** (included free in AMD Vivado/Vitis Standard Edition)
2. Clone AMD Vitis DSP Library (2024.2):
   ```bash
   git clone --branch 2024.2 --depth 1 https://github.com/Xilinx/Vitis_Libraries.git ~/Vitis_Libraries
   ```
3. Compile & simulate any of the 3 profiles (`PROFILE=0` `256×64`, `PROFILE=1` `1024×512`, `PROFILE=2` `2048×1024`):
   ```bash
   make aie-x86sim PROFILE=1
   make aie-sim    PROFILE=1
   ```
