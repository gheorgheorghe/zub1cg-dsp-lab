# ZUBoard 1CG DSP & Control Lab — Agent Rules

FPGA SoC hardware/DSP lab targeting the **Avnet ZUBoard 1CG** (AMD Zynq UltraScale+ `XCZU1CG`: dual Cortex-A53, dual Cortex-R5F, ~37.4k LUTs, 216 DSP48E2, 3.8 Mb BRAM, 1 GB LPDDR4) on **Linux + Vivado/Vitis 2024.2 + SystemVerilog + cocotb/Verilator + Python**.

See `docs/PLAN.md` for the Stage 0 → Stage 3 roadmap, and `docs/STAGE1_HANDOFF.md` for the complete Stage 1 (Gyro-Land) silicon sign-off, live benchmark scorecard, and session handoff.

## Repository Map

- `model/` — Python golden models, fixed-point quantization studies (`fixed_point.py`, `mems_gyro_model.py`, `mems_gyro_advanced.py`), and pytest suite (`test_mems_model.py`).
- `rtl/common/` — Reusable AXI4-Lite/AXI4-Stream and DSP primitives (`axil_regfile.sv`, `sv_nco_cordic.sv`, `sv_lockin.sv`, `sv_pi_ctrl.sv`, `stage0_dsp_slot.sv`).
- `rtl/mems_hil/` — Stage 1 2-DOF MEMS vibratory gyro plant, controller, and AXI wrapper (`mems_plant_2dof.sv`, `mems_ctrl_top.sv`, `mems_hil_top.sv`, `mems_hil_axis_wrap.sv`, `stage1_bd_wrap.v`).
- `sim/` — `cocotb` + Verilator testbenches (`test_nco.py`, `test_stage0_slot.py`, `test_lockin_pi.py`, `test_mems_plant.py`, `test_mems_closed_loop.py`, `test_stage1_axis.py`).
- `hw/` — Tcl-scripted Vivado 2024.2 block design and bitstream builds (`hw/scripts/create_bd.tcl`, `hw/scripts/build_bit.tcl`), constraints (`hw/constraints/zub1cg_base.xdc`), and Avnet board files.
- `sw/` — Vitis 2024.2 bare-metal firmware (`sw/a53_net_bridge/src/main.c` for lwIP UDP ↔ AXI-Lite/DMA, `sw/r5f_realtime/src/main.c` for deterministic control), `build_vitis.py`, and XSDB JTAG scripts (`boot_jtag.tcl`, `diag_jtag.tcl`, `mdio_ksz9131.tcl`).
- `host/` — Linux host telemetry, live FPGA benchmarks, and mock client (`zuboard_client.py`, `gyro_dashboard.py`, `benchmark_fpga_vs_float.py`, `run_temp_ramp_hw.py`, `run_v3_fpga_demos.py`, `run_v4_selfcal_fpga_demo.py`).
- `studies/` — GitHub Pages interactive HTML explainers, plots, JSON benchmarks, and hardware bring-up postmortems (`studies/bugs/`).
- `video/` — 3b1b-style explainer video generation scripts.

## Exact Commands

Use the repo virtualenv (`.venv/bin/python`) via `Makefile` targets:

```bash
make check         # Fast gate: Verilator lint + Ruff Python lint + regmap sync + golden models + mock host
make lint          # Verilator --lint-only -Wall --sv on all RTL
make lint-py       # Ruff static checks on host/model/sim/tools
make lint-regmap   # Verify Tcl/RTL/C/Python register base addresses & byte offsets match
make sim           # Full cocotb + Verilator RTL regression suite
make test-model    # Python fixed-point bit-width study + golden model pytest
make mock-host     # Offline host UDP client sanity check (--mock)
```

Vivado/Vitis/Hardware targets (require sourcing `/tools/Xilinx/Vivado/2024.2/settings64.sh`; default `PROJECT=stage1_mems`, or `PROJECT=stage0`):

```bash
make bd            # Generate Vivado block design
make bit           # Full synth/impl/bitstream + .xsa + timing/util reports
make sw            # Build A53 + R5F firmware via Vitis Unified IDE
make boot          # JTAG boot via xsdb sw/boot_jtag.tcl
```

## Hardware, DSP & Verification Invariants

1. **Run `make check` (and relevant `make sim-*`) before touching Vivado:** `make check` mechanically enforces Verilator RTL lint, Python Ruff checks, cross-layer register-map sync (`tools/check_regmap_sync.py`), golden models, and mock host sanity.
2. **Golden-model traceability:** When modifying fixed-point bit widths, CORDIC/NCO phase scaling, lock-in demodulation, or PI anti-windup in RTL, verify against `model/fixed_point.py` and `model/mems_gyro_model.py` rather than eyeballing waveforms.
3. **Known ZUBoard 1CG bring-up traps (do not regress):**
   - **LPDDR4 collision (`studies/bugs/bug01_a53_r5f_ddr_collision.html`):** Keep Cortex-A53 and Cortex-R5F linker memory regions strictly disjoint; align AXI-DMA buffers to 64-byte cache lines and manage cache flush/invalidate around transfers.
   - **KSZ9131RNX GbE PHY (`studies/bugs/bug02_ksz9131_rgmii_txc_dll.html`):** Preserve the RGMII TXC 2 ns DLL configuration / `sw/mdio_ksz9131.tcl` behavior when editing networking or PHY setup.
   - **36-bit split-register tear (`studies/bugs/bug03_36bit_split_reg_tear.html`):** Never write multi-word live AXI-Lite registers (`0x94/0x98`, `0x54..0x70`) across sign/carry boundaries while PL ticks run—use `set_rate_dps_atomic` (`CTRL[0]` pause) on Stage 1 v4 and shadow-latch-on-MSB commit in all new RTL.
   - **JTAG boot ordering (`sw/boot_jtag.tcl`):** Program the PL bitstream *before* calling `psu_ps_pl_isolation_removal`.
   - **Expansion headers:** ZUBoard 1CG high-speed connectors are mechanically SYZYGY-like but not strictly SYZYGY-compliant on power/VIO rails—never assume standard SYZYGY pinout/voltages.
5. **Vivado reproducibility:** Make hardware changes in `hw/scripts/*.tcl` and `hw/constraints/*.xdc`, never as unscripted GUI-only edits in `hw/build/`.
6. **Studies & plots:** When adding a new HTML report or figure under `studies/`, keep it mobile-friendly, self-contained, and indexed from `studies/index.html` (and update thumbnails via `model/make_study_thumbs.py` if adding a card). **Theme & plot standards:** Default to the **Observatory Light Theme** (see `/gemini/AGENTS.md` and `/gemini/report-theme/observatory_light.py`: `--bg: #FAF9F6`, `--surface: #FFFFFF`, `--ink: #161B22`, white plot backgrounds — never dark default), use a **MATLAB Parula-like colorscale** (`#352A87 → #0F6CD6 → #1AA0B2 → #6EBE74 → #F6C437 → #F9FB0E`) for all 2D/3D surface, contour, and heatmap plots, and keep narrative prose in clear plain English (lint with `/gemini/gpu-dsp-ml-lab/prose_polisher/tech_voice_gate.py --lint-html`).
