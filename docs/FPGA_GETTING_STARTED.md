# ZUBoard 1CG (`XCZU1CG`) FPGA Getting-Started & Architecture Handbook

**Companion Report:** [Cocotb Technical Report](COCOTB_REPORT.md) (deep dive into our `cocotb 1.9.2` + `Verilator 5.020` RTL verification stack and AI-coding advantages)  
**Target Silicon:** Avnet ZUBoard 1CG (`xczu1cg-sbva484-1-e`: Dual Cortex-A53, Dual Cortex-R5F, `37,440` CLB LUTs, `74,880` FFs, `216` DSP48E2, `108` BRAM36K, `1 GB` LPDDR4)  
**Toolchain:** Linux + AMD Vivado/Vitis `2024.2` + SystemVerilog + `cocotb`/`Verilator` + Python `3.12`  
**Primary Ground Truth:** Verified directly against [Makefile](../Makefile), [create_bd.tcl](../hw/scripts/create_bd.tcl), [build_bit.tcl](../hw/scripts/build_bit.tcl), [synth_stage1_hil_ooc.tcl](../hw/scripts/synth_stage1_hil_ooc.tcl), [synth_stage2_radar_ooc.tcl](../hw/scripts/synth_stage2_radar_ooc.tcl), [build_vitis.py](../sw/build_vitis.py), [boot_jtag.tcl](../sw/boot_jtag.tcl), [sw/a53_net_bridge/src/main.c](../sw/a53_net_bridge/src/main.c), [sw/r5f_realtime/src/main.c](../sw/r5f_realtime/src/main.c), and local post-route Vivado reports (`hw/build/*.rpt`).

---

## 1. Drift Audit of Existing Getting-Started Docs

This repository already includes two HTML guides — [fpga_build_from_scratch_guide.html](../studies/fpga_build_from_scratch_guide.html) (installation through Tcl BD/Vitis) and [fpga_run_and_flash_guide.html](../studies/fpga_run_and_flash_guide.html) (operator runbook for offline sims, JTAG flashing, and live UDP demos) — plus [pl_ps_devicetree_crash_course.html](../studies/pl_ps_devicetree_crash_course.html). Their core board-hookup, SW2 JTAG switch map, and Vivado install sections remain accurate, **but the following hardware/firmware specs have drifted behind current `main`:**

| Topic | What Existing HTML Guides Still Claim | Current Verified Ground Truth (Primary Sources) |
| :--- | :--- | :--- |
| **Stage 1 PL Clock & Architecture** | `100 MHz` PL (`pl_clk0`), single-axis (`53/216` DSP, `11,514` LUT, `WNS +1.563 ns`) | **`200.000 MHz`** PL via `clk_wiz_pl` (`PRIM_SOURCE = Global_buffer`, [create_bd.tcl](../hw/scripts/create_bd.tcl)); **3-Axis Parallel DRG Triad** (`24,802` LUTs `66.2%`, `20,546` FFs `27.4%`, `174/216` DSP `80.6%`, `4.5` BRAM36, **`WNS +0.004 ns`**, `0/74,442` failing paths in `hw/build/zub1cg_stage1_mems_timing_summary.rpt`) |
| **Cocotb Regression Suite** | "6 cocotb testbenches (`~18 s`)" | **7 testbenches** (added Stage 2 [test_radar_rdm_cfar.py](../sim/test_radar_rdm_cfar.py)); individual targets take **`1–14 s`** warm/cold, while [test_mems_closed_loop.py](../sim/test_mems_closed_loop.py) runs `5.85M` cycles (`155 s`) due to per-clock VPI polling (see [COCOTB_REPORT.md](COCOTB_REPORT.md)) |
| **Fast Vivado Iteration (OOC)** | Not covered (jumps straight from `cocotb` to full 4.5-min BD bitstream) | Dedicated **Out-of-Context (OOC)** scripts ([synth_stage1_hil_ooc.tcl](../hw/scripts/synth_stage1_hil_ooc.tcl), [synth_stage2_radar_ooc.tcl](../hw/scripts/synth_stage2_radar_ooc.tcl)) close LUT/BRAM/DSP/Fmax in ~1 min (`206.4 MHz` Stage 1, `237.0 / 224.7 MHz` Stage 2 Radar) before touching the Zynq BD |
| **A53 UDP-DMA Protocol** | 3 commands (`0x01` read, `0x02` write, `0x03` S2MM capture) | **5 commands** in [sw/a53_net_bridge/src/main.c](../sw/a53_net_bridge/src/main.c): adds **`CMD_DMA_TX_LOAD` (`0x04`)** and **`CMD_DMA_STREAM` (`0x05`)** for simultaneous bidirectional MM2S+S2MM DMA (`65,536`-word RX / `16,384`-word TX DDR4 buffers, 24-word Triad frames) |
| **Cortex-R5F Firmware & Traps** | Basic bring-up supervisor; mentions Bug #01 & #02 only | Full autonomous **1 kHz SelfCal+GN + 8-stage time-sliced INT8 TCN** (`346–385 µs` WCET, zero heap/libm), mandatory Vitis `-O2` `UserConfig.cmake` override ([build_vitis.py](../sw/build_vitis.py)), 32-bit `XTime` modular wrap fix ([sw/r5f_realtime/src/main.c](../sw/r5f_realtime/src/main.c)), and **Bug #03** split-register zero-crossing tear ([bug03](../studies/bugs/bug03_36bit_split_reg_tear.html)) |

---

## 2. Fastest Path From Scratch to Live Silicon (5-Stage Workflow)

Never debug math in RTL, never debug RTL timing in a full Block Design, and never debug register wiring on live silicon. Always advance strictly left-to-right across the five stages below:

```mermaid
flowchart LR
    S1["1. Golden Model & Q-Format (make test-model: 0.83 s)"]
    S2["2. Lint + cocotb RTL Sim (make lint: 0.25 s, sim-*: 1–14 s)"]
    S3["3. Vivado OOC Synth+Route (synth_*_ooc.tcl: ~60–90 s)"]
    S4["4. Full BD Bitstream + Vitis FW (make bit ~4.5 m, make sw ~1.8 m)"]
    S5["5. XSDB JTAG Boot + Live UDP (make boot ~8 s, RTT 0.34 ms)"]

    S1 -->|"Bit-width & stability proved"| S2
    S2 -->|"SFDR / SQNR / 0-LSB / AXI pass"| S3
    S3 -->|"LUT / BRAM / DSP / WNS > 0"| S4
    S4 -->|"WNS > 0 & readelf DDR disjoint"| S5
```

### Stage 1 — Python Golden Model & Fixed-Point Bit-Width Proof (`~0.8 s`)
- **Command:** `make test-model` (runs [fixed_point.py](../model/fixed_point.py) + `pytest model/test_mems_model.py`).
- **What you lock down here:** Discrete-time physics stability, control-loop margins (`PLL/AGC/CLQ/FTR` or radar matched-filter/CFAR), and **exact Q-format widths** before writing a single line of SystemVerilog.
- **Why it pays off immediately:** Running `model/fixed_point.py` proves mathematically why high-Q (`Q = 10^6`) resonators *cannot* use standard 18-bit or 24-bit fixed-point state registers (18-bit blows up to `Q = inf`; 24-bit suffers **`34.36%`** Q error because the damping kick rounds to `0`; 40–48-bit hits **`0.103%`**).

### Stage 2 — Verilator Lint + `cocotb` Cycle-Accurate Verification (`0.25 s` + `1–14 s`)
- **Commands:** `make lint` (`0.25 s`, `verilator --lint-only -Wall --sv`), then targeted `make sim-<target>` (e.g., `make sim-nco`, `make sim-stage1-axis`, `make sim-radar`).
- **Deep Dive:** See [COCOTB_REPORT.md](COCOTB_REPORT.md) for the complete inventory, measured cycle throughput (`23k–39k` cyc/s), architectural advantages, and AI-coding patterns.
- **Gate to pass before Vivado:** Zero `-Wall` warnings; quantitative assertions against Python/NumPy oracles (`SFDR > 90 dBc`, `RDM SQNR > 50 dB`, `0-LSB` CFAR match); randomized 30–40% AXI-Stream `tready` backpressure; and split-register sign-crossing checks if any config register exceeds 32 bits.

### Stage 3 — Vivado Out-of-Context (OOC) Hardware Closure (`~60–90 s`)
- **Commands:**
  ```bash
  source /tools/Xilinx/Vivado/2024.2/settings64.sh
  # Stage 1 HIL core @ 200 MHz:
  CLK_PERIOD_NS=5.0 vivado -mode batch -source hw/scripts/synth_stage1_hil_ooc.tcl
  # Stage 2 Radar core (sweep 64x32 or 256x64 @ 100 or 200 MHz):
  N_RANGE=256 M_PULSES=64 CLK_PERIOD_NS=5.0 vivado -mode batch -source hw/scripts/synth_stage2_radar_ooc.tcl
  ```
- **Why this is the #1 practitioner accelerator:** Compiling only your custom SystemVerilog top with `-mode out_of_context` (bypassing Zynq PS, SmartConnect, and AXI-DMA) runs synth + `opt_design` + `place_design` + `phys_opt_design` + `route_design` in ~1 minute and writes machine-readable `summary.txt` + `post_route_util_hier.rpt`. This is how we caught and fixed both the **48.5× FFT LUT blowup** (`35,345 → 728` LUTs) and **24× CA-CFAR LUT blowup** (`53,481 → 2,268` LUTs) and closed `237 / 225 MHz` OOC timing without touching the Block Design.

### Stage 4 — Reproducible Full SoC Bitstream + Dual-Core Vitis Firmware (`~4.5 min` + `~1.8 min`)
- **Commands:**
  ```bash
  source /tools/Xilinx/Vitis/2024.2/settings64.sh
  make board-files                     # One-time: sparse-checkout Avnet ZUBoard 1CG 2024.2 board files
  make bit PROJECT=stage1_mems         # Runs create_bd.tcl -> synth -> impl (phys_opt) -> .bit + .xsa
  make sw  PROJECT=stage1_mems         # Runs sw/build_vitis.py: BSP + KSZ9131 patch + A53 + R5F (-O2, disjoint DDR)
  ```
- **Hard automated gates built into the scripts:** [build_bit.tcl](../hw/scripts/build_bit.tcl) aborts with a hard error if `WNS < 0.0 ns`; [build_vitis.py](../sw/build_vitis.py) asserts the KSZ9131 PHY patch applied cleanly, patches disjoint LPDDR4 linker scripts, forces `-O2` in `UserConfig.cmake`, and verifies both `.elf` binaries exist.

### Stage 5 — XSDB JTAG Boot & Live GbE UDP Verification (`~8 s` boot, `0.34 ms` RTT)
- **Offline host sanity check first (`0.06 s`, no board needed):** `make mock-host`
- **Live silicon boot & probe:**
  ```bash
  make boot PROJECT=stage1_mems        # Runs sw/boot_jtag.tcl (PL .bit BEFORE isolation removal, then R5F + A53)
  # Wait ~2 s for KSZ9131 1000BASE-T autonegotiation, then verify link:
  ping -c 2 192.168.1.10
  .venv/bin/python host/zuboard_client.py --host 192.168.1.10 --freq-hz 16000 --samples 2048
  ```

---

### Minimal 5-File Recipe: Dropping a Brand-New DSP or Control System Into Our Shell

Our Stage 0 shell (`axi_dma_0` + `smc_ctrl` + `smc_dma` + `zynq_ps` + `lwIP` UDP + JTAG boot) consumes a fixed overhead of only **`~4,189` LUTs (`11.2%`), `~6,756` FFs (`9.0%`), `3.0` BRAM36K (`2.8%`), and `0` DSP48E2** (verified verbatim from `hw/build/zub1cg_stage0_hier_utilization.rpt`), leaving **`33,250` LUTs, `68,120` FFs, `105` BRAM36K, and all `216` DSP48E2** for your custom core.

To build and test a completely new DSP/control system (e.g., Stage 2 Radar slot, motor FOC, RF DDC) from scratch **without touching Zynq PS, LPDDR4, lwIP, AXI-DMA, or JTAG boot**, modify/add exactly **5 contract touchpoints**:

1. **RTL Slot + Thin Verilog-2001 BD Wrapper (`rtl/<proj>/<proj>_axis_wrap.sv` + `<proj>_bd_wrap.v`):**
   - Implement your SystemVerilog core with a 32-bit AXI4-Lite slave (`0x8001_0000`, `4 KB` window, exposing a unique `VERSION` register) and 32-bit AXI4-Stream `s_axis` (from DMA MM2S) / `m_axis` (to DMA S2MM, asserting `tlast` cleanly on every DMA burst boundary!).
   - Wrap it in a thin **Verilog-2001** module modeled on [stage1_bd_wrap.v](../rtl/mems_hil/stage1_bd_wrap.v) carrying the two `X_INTERFACE_INFO`/`X_INTERFACE_PARAMETER` attributes on `aclk`/`aresetn`—Vivado IP Integrator refuses to instantiate raw SystemVerilog as a `create_bd_cell -type module` reference directly, so the `.v` shim is mandatory.
2. **Cocotb Testbench (`sim/test_<proj>.py` + [Makefile](../Makefile)):**
   - Add a `make lint` target and a `make sim-<proj>` target verifying math vs. Python golden model, `TLAST` burst lengths, random `tready` backpressure, and multi-word register atomicity.
3. **Vivado OOC + Block Design Registration (`hw/scripts/synth_<proj>_ooc.tcl` + [create_bd.tcl](../hw/scripts/create_bd.tcl)):**
   - Close timing/area standalone in OOC first, then add one `elseif {$project_sel eq "<proj>"}` block in [create_bd.tcl](../hw/scripts/create_bd.tcl) setting `proj_name`, `slot_module`, `rtl_files`, and `pl_clk_mhz` (`100` or `200`).
4. **Firmware Contract (often zero edits to A53!):**
   - [sw/a53_net_bridge/src/main.c](../sw/a53_net_bridge/src/main.c) is already a generic UDP ↔ `0x8001_0000` AXI-Lite + bidirectional MM2S/S2MM DMA bridge (`0x01`–`0x05`). Only touch [sw/r5f_realtime/src/main.c](../sw/r5f_realtime/src/main.c) if you need an autonomous deterministic `1 kHz` Cortex-R5F control supervisor (otherwise R5F gracefully falls back to heartbeat mode).
5. **Host Python Client (`host/run_<proj>.py`):**
   - Subclass or call `ZUBoardClient` from [host/zuboard_client.py](../host/zuboard_client.py) with `--mock` support so plotting/analysis works offline before hitting `192.168.1.10:5000`.

---

## 3. System Partitioning & Architecture Decisions (With Reasoning)

### Where Does Each Workload Belong on `XCZU1CG`?

| Compute Engine | Hard Ceiling on `XCZU1CG` | Latency / Throughput Sweet Spot | Put Here | Keep Out of Here | Proven Repo Examples |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PL — Hand-Written SystemVerilog** | `33.2k` net LUTs, `216` DSP48E2, `105` net BRAM36 (`100–237 MHz`) | `5–10 ns` cycle-exact, deterministic streaming, custom bit widths (`36–48b`) | High-rate DSP (NCO, lock-in, FFT, corner-turn, 2D CA-CFAR), custom high-Q fixed-point physics plants, AXI-Stream framers | Complex branching FSMs, slow `1 Hz–1 kHz` matrix inversions, networking stacks | [mems_hil_axis_wrap.sv](../rtl/mems_hil/mems_hil_axis_wrap.sv) (`200 MHz`, `174` DSP), [sv_radar_rdm_cfar_top.sv](../rtl/radar_rf/sv_radar_rdm_cfar_top.sv) (`224.7 MHz`, `16` DSP, `33.2 µs`/CPI) |
| **PL — Vitis HLS (C++ → RTL)** | Shares same PL fabric (`xczu1cg`) | `10–500 µs` structured tensor/linear-algebra loops (`II=1` MAC arrays) | Quantized neural accelerators (INT8/Q10 Conv, GRU, Split-KalmanNet, `(2+1)D` TBD) where C++ `csim` gives `0-LSB` parity | Bit-exact low-level AXI-Lite/Stream glue, custom multi-bank BRAM parity hacks | `zu1cg_neural_tracker` (`17.1 µs`, `107` DSP), `3D Split-KalmanNet U=8` (`54.7 µs`, `114` DSP, `103.2 MHz`), `(2+1)D TBD U=32` (`10.1k` LUT, `99` DSP, `123.6 MHz`) |
| **PS — Cortex-R5F (`500 MHz`, Bare-Metal)** | `255 MB` DDR (`0x3000_0000..0x3FEF_FFFF`) + ATCM, `1,000 µs` @ `1 kHz` | `50–400 µs` deterministic hard real-time, zero OS jitter | Autonomous control state machines, Gauss-Newton / EKF / LMS calibration, fault watchdogs, time-sliced INT8 TCN inference | High-throughput GbE packet parsing, dynamic `malloc`, `libm` transcendental spikes | [sw/r5f_realtime/src/main.c](../sw/r5f_realtime/src/main.c): `1 kHz` SelfCal+GN + 8-stage sliced TCN (`346–385 µs` WCET, `>61%` headroom) |
| **PS — Cortex-A53 (`1.2 GHz`, Bare-Metal + lwIP)** | `768 MB` DDR (`0x0000_0000..0x2FFF_FFFF`) | `~0.34 ms` GbE UDP RTT, bulk 64-bit HP0 AXI-DMA bursts | Host telemetry bridge (`lwip220`), DMA buffer orchestration, cache management, bulk dataset streaming | Hard real-time control loops (lwIP/Ethernet jitter breaks deterministic control!) | [sw/a53_net_bridge/src/main.c](../sw/a53_net_bridge/src/main.c): UDP `0x01–0x05`, `256 KB` RX + `64 KB` TX DMA ring |

### Engineering Reasoning Behind Our 6 Core Design Decisions

1. **Tcl-Scripted Block Designs (`create_bd.tcl`) + `synth_checkpoint_mode None` — Never Commit `.xpr`:**
   - *Why:* Vivado GUI `.xpr` trees generate thousands of binary/XML files that break across minor tool versions and cannot be reviewed in Git. Scripting the entire BD in [create_bd.tcl](../hw/scripts/create_bd.tcl) guarantees exact deterministic addresses (`0x8000_0000` DMA, `0x8001_0000` DSP slot) and clean diffs. Setting `synth_checkpoint_mode None` is mandatory because Vivado's default per-IP OOC synthesis silently drops SystemVerilog module-reference cells (`dsp_slot_0`) to unresolved black boxes (`DRC INBB-3`).
2. **Strang-Split Symplectic Integration & `Q4.44` / `Q-6.42` Fixed-Point Scaling:**
   - *Why:* Naive Euler integration injects artificial numerical damping/anti-damping that destroys `Q = 10^5–5×10^6` gyro ringdowns. Strang splitting (`Kick → Exact 2D Rotation → Kick`) preserves energy symplectically, and sizing states to 48-bit `Q4.44` with `36`-bit `Q-6.42` kicks maps cleanly onto native `27×18` DSP48E2 cascades while achieving **`+0.007%`** Q error at `Q=100k` and **`+0.070%`** at `Q=1M` (verified live in [test_mems_plant.py](../sim/test_mems_plant.py)).
3. **Explicit BRAM-Friendly Banking (Pease 2-Bank Parity FFT & 9-Bank CA-CFAR):**
   - *Why:* Vivado refuses to infer Block RAM (`RAMB18E2`/`RAMB36E2`) whenever RTL performs combinational reads or `>2` simultaneous accesses per array—silently falling back to distributed LUTRAM/FFs. Writing [sv_fft_radix2.sv](../rtl/radar_rf/sv_fft_radix2.sv) with `(bank = ^addr, slot = addr >> 1)` across two 1-port BRAMs cut 256-pt LUTs **48.5×** (`35,345 → 728`), and banking [sv_ca_cfar_2d.sv](../rtl/radar_rf/sv_ca_cfar_2d.sv) into 9 synchronous 1-port BRAMs + a 3×3 sliding register window cut LUTs **24×** (`53,481 → 2,268`) with `0-LSB` cocotb parity.
4. **Sequential FSM DSP Sharing vs. `200 MHz` `clk_wiz` (`Global_buffer`) Pipelining:**
   - *Why:* On an `XCZU1CG` (only `216` DSP48E2), time-multiplexing multipliers via a small FSM (`58` DSP/axis) lets all **3 gyro axes run simultaneously in lockstep** (`174/216` DSP = `80.6%`) at `200 MHz` (`6.25 MHz/axis` Turbo = `18.75 MHz` aggregate — `10.9×` faster than `100 MHz` 1-axis). Synthesizing `200 MHz` from `pl_clk0` (`100 MHz`) via `clk_wiz_pl` with `PRIM_SOURCE = Global_buffer` preserves the Avnet board preset's IOPLL/GbE/LPDDR4 clocks untouched while enabling `STEPS.PHYS_OPT_DESIGN` + `POST_ROUTE_PHYS_OPT_DESIGN` in [build_bit.tcl](../hw/scripts/build_bit.tcl) to close `WNS = +0.004 ns`.
5. **Shadow-Latched Multi-Word AXI Registers + Bidirectional MM2S/S2MM DMA (`0x04`/`0x05`):**
   - *Why:* Any register wider than 32 bits updated over 32-bit AXI-Lite across multiple transactions will tear mid-update if the PL reads it asynchronously (Bug #03). New RTL must shadow-latch `lo` words and commit atomically on the MSB write (or stream tightly packed 32-bit frames over AXI-DMA MM2S via `CMD_DMA_TX_LOAD` + `CMD_DMA_STREAM`).
6. **Zero-`libm`, Zero-Heap, Time-Sliced Real-Time Firmware on Cortex-R5F:**
   - *Why:* Running an 8-block INT8 TCN synchronously inside one 1 ms R5F tick blew the deadline (`2,520 µs > 1,000 µs`). Slicing it across 8 consecutive 1 ms ticks (`1` block/ms, `0-LSB` identical output) slashed peak WCET **7.0×** to **`346–385 µs`** while keeping worst-case stack at `~1.6 KB` (`8 KB` limit) and zero dynamic memory fragmentation.

---

## 4. Non-Negotiable ZUBoard 1CG Traps & Guardrails

Every rule below was paid for by a real hardware or toolchain failure in this repo. Treat these as hard invariants:

| # | Trap / Failure Mode | Root Cause | Exact Fix Location | Automated Regression Guard |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **A53 / R5F LPDDR4 Collision** ([bug01](../studies/bugs/bug01_a53_r5f_ddr_collision.html)) | Default Vitis linker scripts map both A53 and R5F to `0x0..0x3FF0_0000`, silently corrupting each other's stacks/DMA buffers | [build_vitis.py](../sw/build_vitis.py): A53 `0x0..0x2FFF_FFFF` (`768 MB`), R5F `0x3000_0000..0x3FEF_FFFF` (`255 MB`) + `64 B` cache-line DMA alignment & `Xil_DCacheFlush/Invalidate` | `readelf -lW` disjoint LOAD segment check after every `make sw` |
| **2** | **KSZ9131RNX GbE Dead Link / Corrupt TX** ([bug02](../studies/bugs/bug02_ksz9131_rgmii_txc_dll.html)) | Vitis `lwip220` lacks Microchip PHY ID `0x0022` and leaves RGMII TXC 2 ns DLL bypassed | [build_vitis.py](../sw/build_vitis.py) auto-patches `xemacpsif_physpeed.c` (MMD2 `0x4C`/`0x4D` RGMII-ID DLL) + [mdio_ksz9131.tcl](../sw/mdio_ksz9131.tcl) | Hard `RuntimeError` in `build_vitis.py` if patch fails; verify `1000 Mbps` + `ping 192.168.1.10` |
| **3** | **36-Bit Split-Register Zero-Crossing Tear** ([bug03](../studies/bugs/bug03_36bit_split_reg_tear.html)) | Two 32-bit AXI-Lite writes (`0x94`/`0x98`) over `~0.34 ms` UDP crossed `0 °/s`, tearing `hi` nibble to `±139,882 °/s` (`49,037 °/s` RMS) | Host `set_rate_dps_atomic` (pauses `CTRL[0]` across `hi` change); shadow-latch-on-MSB commit in all new `>32`-bit RTL | `cocotb` rule: test `+LSB ↔ −LSB` sign crossings with `≥2` PL ticks between `lo` and `hi` writes |
| **4** | **Vivado BD `DRC INBB-3` Black Box** | Default BD OOC checkpoints turn SV `create_bd_cell -type module` into unresolved black boxes | [create_bd.tcl](../hw/scripts/create_bd.tcl): `set_property synth_checkpoint_mode None [get_files $bd_file]` | `build_bit.tcl` checks `impl_1` completion; keep `.v` top shim + global BD synth |
| **5** | **Vivado BRAM-to-LUT Explosion (24×–48.5×)** | Combinational reads or multi-port collisions prevent `RAMB18E2` inference (`35k–53k` LUTs) | Synchronous 1-port banked BRAMs in [sv_fft_radix2.sv](../rtl/radar_rf/sv_fft_radix2.sv) and [sv_ca_cfar_2d.sv](../rtl/radar_rf/sv_ca_cfar_2d.sv) | Always inspect `post_synth_util_hier.rpt` in OOC before BD integration |
| **6** | **Vitis 2024.2 Silent `-O0` Override** | New Vitis 2024.2 apps append `-O0` via `UserConfig.cmake` *after* BSP `-O2`, breaking real-time WCET | [build_vitis.py](../sw/build_vitis.py) rewrites `USER_COMPILE_OPTIMIZATION_LEVEL -O2` for both A53 and R5F | Hard `RuntimeError` in `build_vitis.py` if `-O0` replacement misses |
| **7** | **R5F `XTime` 32-Bit Rollover Hang @ `42.95 s`** | Vitis `xiltimer` (`ttcps.c`) backs `u64 XTime` with a 32-bit `100 MHz` TTC counter and zeroes upper 32 bits | [sw/r5f_realtime/src/main.c](../sw/r5f_realtime/src/main.c): 32-bit signed modular deadline `(int32_t)(now - next_deadline) < 0` | Continuous silicon endurance soak `> 60 s` (verified past `167 s` / ~4 wraps) |
| **8** | **JTAG Boot Order & Expansion Pinout** | Removing PS-PL isolation before `fpga -file` hangs AXI buses; ZUBoard high-speed headers are *not* strictly SYZYGY-compliant on power/VIO rails | [boot_jtag.tcl](../sw/boot_jtag.tcl): program `.bit` *before* `psu_ps_pl_isolation_removal`; verify schematic VIO before wiring headers | Always boot via `make boot` (`sw/boot_jtag.tcl`), never manual ad-hoc XSDB order |

---

## 5. Live External Verification Scorecard

Every offline onboarding command and cross-file hardware invariant quoted in this handbook was independently executed and cross-checked against raw source files and post-route Vivado `.rpt` reports:

| Check | Command / Source | Result |
| :--- | :--- | :--- |
| **RTL Strict Lint** | `make lint` (`Verilator 5.020 --lint-only -Wall --sv`, 4 tops) | **PASS** — `0.25 s`, `0` warnings |
| **Golden Model & Q-Study** | `make test-model` (`fixed_point.py` + `pytest model/test_mems_model.py`) | **PASS** — `0.83 s`, `6/6` passed (`Q=1M`: 18b=`inf`, 24b=`34.36%`, 48b=`0.103%`) |
| **Offline Host UDP Client** | `make mock-host` (`host/zuboard_client.py --mock --samples 2048`) | **PASS** — `0.06 s`, `VERSION=0x5A550001`, `Peak mag = 32760.7 LSB` |
| **Base Address Parity** | Cross-check [create_bd.tcl](../hw/scripts/create_bd.tcl), A53 `main.c`, R5F `main.c` | **PASS** — `DSP_SLOT_BASEADDR = 0x80010000`, `AXI-DMA = 0x80000000` (exact match) |
| **`VERSION` Register Parity** | Cross-check RTL (`axil_regfile.sv`, `mems_hil_axis_wrap.sv`), host, cocotb | **PASS** — Stage 0 `0x5A550001`, Stage 1 `0x5A550104` (exact match) |
| **Post-Route Timing `.rpt`** | `hw/build/zub1cg_stage0_timing_summary.rpt`, `hw/build/zub1cg_stage1_mems_timing_summary.rpt` | **PASS** — Stage 0: `100.000 MHz`, `WNS +6.117 ns` (`0/29,989` fail); Stage 1: `200.000 MHz`, `WNS +0.004 ns` (`0/74,442` fail) |
| **Post-Route Util `.rpt`** | `hw/build/zub1cg_stage0_hier_utilization.rpt`, `hw/build/zub1cg_stage1_mems_hier_utilization.rpt` | **PASS** — Stage 0: `5,671` LUT / `8,505` FF / `3.0` BRAM36 / `0` DSP; Stage 1: `24,802` LUT / `20,546` FF / `4.5` BRAM36 / `174` DSP |
| **OOC Closure Summaries** | `stage1_hil_200mhz`, `64x32_200mhz`, `256x64_200mhz` `summary.txt` | **PASS** — `206.36 MHz` (`+0.154 ns`), `236.97 MHz` (`+0.780 ns`), `224.72 MHz` (`+0.550 ns`) |
| **Dual-Core ELF LPDDR4 Map** | `readelf -lW` on `a53_net_bridge.elf` & `r5f_realtime.elf` | **PASS** — A53: `0x00000000..0x00020A40`, `0x00200000..0x00805300` (`< 0x30000000`); R5F: `0x00000000..0x000007E0` (ATCM), `0x30000000..0x30042B90` (strictly disjoint) |
