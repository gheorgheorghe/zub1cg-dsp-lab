# Cocotb Technical Report: Architecture, Project Usage, Engineering Tradeoffs & AI Coding Advantages

**Scope:** Audit of `zub1cg-dsp-lab` (Stages 0, 1, and 2, including the `200 MHz` 3-Axis Triad & Stage 2 Radar speedups)  
**Companion Handbook:** [FPGA Getting-Started & Architecture Handbook](FPGA_GETTING_STARTED.md)  
**Verified Toolchain:** `cocotb 1.9.2` + `Verilator 5.020` + `pytest` + Python 3.12 (`numpy`, `scipy`) on Linux  
**Codebase Coverage:** **7 cocotb testbenches** (`2,043` lines of Python) verifying **15 RTL modules** (`4,489` lines of SystemVerilog/Verilog)

---

## 1. What Is Cocotb?

**cocotb** (*Coroutine-based Co-simulation TestBench*) is an open-source, MIT-licensed Python verification framework for RTL (SystemVerilog, Verilog, and VHDL). Instead of writing testbenches in SystemVerilog/UVM or VHDL—which must be compiled and run inside the HDL simulator's own limited language—cocotb lets you write testbenches as standard **`async` / `await` Python coroutines** that drive and sample a live RTL simulator in lockstep.

### How It Works Under the Hood

Cocotb does **not** replace the RTL simulator; it embeds Python into the simulator via standard C interfaces (**VPI** for Verilog/Verilator/Icarus/Questa/Xcelium, **VHPI/FLI** for VHDL) through its **GPI** (Generic Procedural Interface) layer:

```mermaid
flowchart LR
    PY["Python Testbench (pytest + @cocotb.test)"]
    MATH["Golden Oracles (NumPy, SciPy, ODEs, Int Refs)"]
    GPI["cocotb GPI / VPI Bridge (libcocotbvpi_verilator)"]
    SIM["Compiled Verilator C++ Binary (Vtop)"]
    RTL["Synthesizable SystemVerilog RTL (DUT)"]

    PY <-->|"Signal reads/writes & triggers (RisingEdge)"| GPI
    PY <-->|"In-process FFTs, SQNR, bit-exact checks"| MATH
    GPI <-->|"Cycle-accurate VPI callbacks"| SIM
    SIM --- RTL
```

1. **Build Phase (`cocotb.runner`):** Our `pytest` entry points call `get_runner("verilator").build(...)`, which compiles the SystemVerilog RTL into a native C++ executable linked against `libcocotbvpi_verilator` with strict `--sv -Wall` lint flags.
2. **Co-Simulation Loop:** When the compiled binary starts, it initializes the embedded Python interpreter and discovers `@cocotb.test()` coroutines.
3. **Coroutine Scheduling:** Each `await RisingEdge(dut.clk)` yields control from Python back to Verilator, which advances combinational and sequential RTL logic to the next clock edge and wakes the Python coroutine. Multiple concurrent coroutines (e.g., clock generator, AXI-Lite master, AXI-Stream producer, monitor) run cooperatively via `cocotb.start_soon(...)`.
4. **Live Inspection & Assertion:** Inside the exact same Python process, the testbench computes `np.fft.fft2()`, checks SFDR/SQNR, evaluates closed-form physics, writes JSON datasets, and fails cleanly with standard Python `assert` tracebacks.

> [!NOTE]
> **Simulator Portability:** Because cocotb talks through VPI/VHPI, the exact same Python testbench can run against **Verilator** (our default, fast cycle-accurate 2-state C++ compilation), **Icarus Verilog** (4-state `X`/`Z` checking), **GHDL**, or commercial simulators (**Questa**, **VCS**, **Xcelium**, **Vivado XSim**) by changing one runner parameter.

---

## 2. How We Use Cocotb Across Our Projects

All custom SystemVerilog RTL verification in this repository runs through `cocotb` + Verilator (whereas our Vitis HLS neural kernels—`zu1cg_neural_tracker`, `zu1cg_split_kalmannet`, `zu1cg_tbd_2p1d`—use ISO C99 `csim` + Vivado OOC implementation because their source is C++, not hand-written SV RTL).

In [Makefile](../Makefile), cocotb forms **Layer 2** of a strict verification pyramid:

```mermaid
flowchart TD
    L0["Layer 0: Verilator Lint (make lint) — 0.25 s, 0 warnings"]
    L1["Layer 1: Python Golden Models (make test-model) — 0.83 s"]
    L2["Layer 2: cocotb + Verilator RTL Suite (make sim) — 7 testbenches"]
    L3["Layer 3: Vivado OOC & Full Bitstream (synth_*_ooc.tcl / make bit)"]
    L4["Layer 4: Live XCZU1CG Silicon via GbE UDP / R5F (make boot)"]

    L0 --> L1 --> L2 --> L3 --> L4
```

### Complete Inventory of Our 7 Cocotb Testbenches

All measurements below were collected live (`Verilator 5.020`, `cocotb 1.9.2`, `VM_TRACE=0`). `Wall Time (Cold)` includes a full Verilator C++ compilation (`always=True` in most runners) plus simulation runtime, while `Sim Only` is pure binary execution time.

| Stage | Make Target & Testbench | DUT / RTL Verified (LOC) | What It Verifies (Key Assertions) | Live Verified Result | Wall Time (Total / Sim Only) | Peak RAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | `sim-nco` · [test_nco.py](../sim/test_nco.py) (`148` LOC) | [sv_nco_cordic.sv](../rtl/common/sv_nco_cordic.sv) (`402` LOC) — **both** CORDIC and `USE_LUT_DSP=1` Taylor modes | Prime-bin (`k=137/4096`) complex Q1.15 error `< 2.5 LSB`, Hann-windowed SFDR `> 90 dBc`, 35% random AXI-Stream `tready` backpressure | **`0.834 LSB`** max err, **`99.38 dBc`** SFDR, `0.765 LSB` under random stalls (both modes) | `10.25 s` / `0.32 s` (2 builds) | `259 MB` |
| **Stage 0** | `sim-slot` · [test_stage0_slot.py](../sim/test_stage0_slot.py) (`114` LOC) | [stage0_dsp_slot.sv](../rtl/common/stage0_dsp_slot.sv) + NCO (`502` LOC) | Exact `TLAST` packet framing (`[63, 127, 191]`) for AXI-DMA S2MM; bit-exact MM2S loopback under 30% random stalls | Exact `TLAST` framing & 64/64 bit-exact loopback | `5.09 s` / `0.06 s` | `259 MB` |
| **Stage 1** | `sim-lockin` · [test_lockin_pi.py](../sim/test_lockin_pi.py) (`138` LOC) | [sv_lockin.sv](../rtl/common/sv_lockin.sv) + [sv_pi_ctrl.sv](../rtl/common/sv_pi_ctrl.sv) (`226` LOC) | 11 kHz I/Q demodulation recovery (`±0.005`), PI clamping at `±1000`, instant anti-windup recovery after 50 saturated ticks | Exact I/Q lock (`0.80, -0.35`), exits sat to `100` in 4 ticks | `9.48 s` / `0.22 s` (2 builds) | `259 MB` |
| **Stage 1** | `sim-plant` · [test_mems_plant.py](../sim/test_mems_plant.py) (`172` LOC) | [mems_plant_2dof.sv](../rtl/mems_hil/mems_plant_2dof.sv) (`415` LOC) | 48-bit Strang-split open-loop ringdown for DRG (`Q=100k`), Micro-HRG (`Q=1M`), Space HRG (`Q=5M`); 200 °/s Coriolis transfer | Q err: **`+0.0070%`** (`100k`), **`+0.0701%`** (`1M`), **`+0.3801%`** (`5M`); Coriolis `0.006969` vs `0.006981` | `19.66 s` / `14.65 s` (`560k` cyc) | `259 MB` |
| **Stage 1** | `sim-closed-loop` · [test_mems_closed_loop.py](../sim/test_mems_closed_loop.py) (`451` LOC) | [mems_hil_top.sv](../rtl/mems_hil/mems_hil_top.sv) + full plant/ctrl stack (`1,642` LOC) | 4-loop closed-loop DRG (`PLL/AGC/CLQ/FTR`, `+100 dps` step, FF angle error `>5×` better), v3 hardware Mode-Reversal bias chopping (`5 dps`), v4 Schmitt Slew-Aware CLQ Freeze (`+400 dps` shock) & `DRIVE_PHI` rotation | `DX=0.9996`, `Rate=99.64 dps`, `FF err=80.4 mdeg` (vs `571.0`); Mode-Rev `est_bias=4.973 dps`; Slew-Freeze CLQ jump `0.8830 → 0.0000` (`3,000` hold ticks) | `155.20 s` / `150.03 s` (`5.85M` cyc @ `39.0k` cyc/s)* | `259 MB` |
| **Stage 1** | `sim-stage1-axis` · [test_stage1_axis.py](../sim/test_stage1_axis.py) (`390` LOC) | [mems_hil_axis_wrap.sv](../rtl/mems_hil/mems_hil_axis_wrap.sv) + 6 submodules (`2,205` LOC) | Full SoC boundary: `VERSION` (`0x5A550104`), AXI4-Lite regfile, 8-word AXI-Stream DMA bursts, Stage 1.5 PRNG noise, v3 Turbo `TICK_DIV=58` ringdown, v4 SelfCal/Slew-Freeze, **3-Axis Parallel Triad** (24-word frames), **bidirectional MM2S+S2MM rate streaming** | All 8 phases pass; `tx_consumed=135/135`, `0` overflows, independent 3-axis FTR separation | `13.87 s` cold (`5.30 s` warm) / `5.07 s` sim (`176k` cyc) | `259 MB` (`45 MB` warm) |
| **Stage 2** | `sim-radar` · [test_radar_rdm_cfar.py](../sim/test_radar_rdm_cfar.py) (`630` LOC) | [sv_radar_rdm_cfar_top.sv](../rtl/radar_rf/sv_radar_rdm_cfar_top.sv), [sv_fft_radix2.sv](../rtl/radar_rf/sv_fft_radix2.sv), [sv_bram_corner_turn.sv](../rtl/radar_rf/sv_bram_corner_turn.sv), [sv_ca_cfar_2d.sv](../rtl/radar_rf/sv_ca_cfar_2d.sv) (`1,811` LOC) | Standalone 64-pt FFT (single/multi-tone, Hann ROM, 40% backpressure) + full 32×64 Ku-band CPI (`13.6 GHz`, `PRF 30 kHz`, 2 moving targets + AWGN) vs NumPy float64 `fft2()` & integer 2D CA-CFAR + JSON benchmark export | RDM Complex SQNR **`54.99 dB`**, Power SQNR **`79.63 dB`**, Corr **`1.00000000`**, **2/2 targets, 0 FA, 0-LSB CFAR parity**, `6,634` cyc (`33.17 µs @ 200 MHz`) | `14.10 s` cold (`1.04 s` warm) / `0.54 s` sim (2 builds) | `259 MB` (`60 MB` warm) |

*\*Note on `sim-closed-loop`: its 3 test cases execute `5,848,223` clock cycles (`~100,000` physics ticks × 58–60 clocks/tick) using single-clock `await RisingEdge(dut.clk)` loops, measuring `38,981` cycles/s across the VPI boundary (see Section 3 & Section 5 for how awaiting `tick_pulse` / `step_done` instead cuts this by ~30–50×).*

### Concrete Ways Cocotb Has Already Paid Off in This Repo

1. **Verifying Massive Area-Reduction Refactors with Zero Functional Regression:**  
   During Stage 2 Vivado timing/area closure (documented in [xczu1cg_silicon_hls_scorecard.html](../studies/xczu1cg_silicon_hls_scorecard.html)):
   - Rewriting [sv_fft_radix2.sv](../rtl/radar_rf/sv_fft_radix2.sv) to a **Pease 2-bank parity BRAM** architecture slashed utilization **48.5×** (`35,345 → 728` LUTs on 256-pt) — validated in **0.03 s** of sim time by `tb_fft_radix2_accuracy`.
   - Rewriting [sv_ca_cfar_2d.sv](../rtl/radar_rf/sv_ca_cfar_2d.sv) into **9 synchronous 1-port BRAM banks + a 3×3 sliding NMS shift window** slashed utilization **24×** (`53,481 → 2,268` LUTs on 256×64) — verified to **0-LSB bit-exact parity** (`cut_power` and `noise_est` integer-identical) in **0.29 s** of sim time by `tb_radar_rdm_cfar_end_to_end`.
   - Optimizing the full Stage 2 CPI pipeline from `48,139` cycles down to **`6,634` cycles** (**7.26×** latency reduction) was regression-gated continuously via `make sim-radar`.
2. **Parameterized Multi-Architecture Verification with Zero Test Duplication:**  
   In [test_nco.py](../sim/test_nco.py), adding the 3-cycle BRAM+DSP Taylor NCO (`USE_LUT_DSP=1`) required only **17 lines** to invoke `runner.build(..., parameters={"USE_LUT_DSP": "1'b1"})` — automatically running the exact same SFDR and backpressure tests on both hardware microarchitectures.
3. **Direct Simulation-to-Publication Data Pipeline:**  
   [test_radar_rdm_cfar.py](../sim/test_radar_rdm_cfar.py) exports the verified RTL vs. float64 RDM matrices, error maps, and CFAR detections directly to [stage2_radar_rdm_cfar_bench.json](../studies/stage2_radar_rdm_cfar_bench.json), which renders the interactive Plotly heatmaps in [stage2_radar_rdm_cfar_rtl.html](../studies/stage2_radar_rdm_cfar_rtl.html).

---

## 3. Engineering Advantages & Honest Tradeoffs

### Comparison Against Alternative RTL Verification Approaches

| Verification Method | Typical Turnaround (Edit → Pass/Fail) | Runtime Speed & Complexity | Host RAM / Disk Footprint | Golden Math & Protocol Ergonomics | Best Fit in Our Lab |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **cocotb + Verilator** *(our stack)* | **`1–14 s`** (`< 1 s` sim for `<10k` cyc) | `~23k–39k` clock-edges/s when awaiting every clk (`O(N_triggers)` Python/VPI calls) | `45–260 MB` RAM · `~0.8 GB` disk | **Best-in-class:** native `numpy`/`scipy`, `pytest`, JSON export, async AXI/backpressure fuzzing | **Primary RTL inner loop** (Stages 0–2 DSP, AXI, control loops) |
| **Pure SystemVerilog TB + Verilator C++** | `5–10 s` (C++ compile + run) | **`1M–10M+`** clock-edges/s (zero Python/VPI boundary overhead) | `~150–300 MB` RAM · `~0.4 GB` disk | Weak math (no native FFT/ODE/SciPy); requires external file I/O (`$readmemh`) for golden vectors | Multi-second real-time RTL soaks (`>10M` cycles) if needed |
| **Vivado XSim (SV / VHDL TB)** | `30–90 s` (elab + sim) | `~50k–200k` events/s (4-state event-driven) | `1–3 GB` RAM · `~92 GB` Vivado/Vitis install | Weak math; GUI-centric waveform inspection; supports Xilinx encrypted IP (e.g., AXI DMA, Zynq VIP) | Full Xilinx IP / encrypted primitive / post-synth netlist checks |
| **SystemVerilog UVM** | `30–120 s` + high upfront boilerplate | Fast in commercial sims (`VCS`/`Questa`); limited in open Verilator | High (commercial EDA licenses) | Industry standard for large ASIC teams & constrained-random coverage; massive boilerplate | Enterprise ASIC sign-off (overkill for small FPGA DSP labs) |
| **MATLAB HDL Verifier** | `20–60 s` (IPC co-sim) | Slower IPC overhead | High RAM + commercial toolboxes | Strong DSP math, but proprietary lock-in and poor Git/CI friendliness | Replaced cleanly by our open Python + cocotb stack |
| **Vitis HLS `csim` + `cosim`** | `5–15 s` (`csim`), `1–3 min` (`cosim`) | Native C++ speed (`csim`) | Included in Vitis (`92 GB`) | Native C/C++ golden parity (`0-LSB`), but only applies to HLS C++ kernels, not hand-written SV RTL | Used alongside cocotb for our HLS neural kernels (`TBD`, `KalmanNet`) |

### Core Advantages of Cocotb

1. **Unified Language Across Golden Model, RTL Testbench, Host Driver & Reports:**  
   Every phase of this lab uses Python (`model/*.py` → `sim/test_*.py` → `host/*.py` → `studies/*.json`). Fixed-point packing helpers (`to_fixed`, `to_s36`, `Q-6.42`, `Q2.22`) and physical constants (`F0_HZ`, `PRF_HZ`, `Ag`) live in one ecosystem—zero copy-paste translation into Verilog hex test-vector files.
2. **Real DSP Metrics Instead of Eyeballing Waveforms:**  
   Cocotb computes **exact quantitative pass/fail gates** in-process: `SFDR > 90 dBc`, `Complex SQNR > 50 dB`, `Power Correlation > 0.999`, `Q-factor error < 0.1%`, and `0-LSB` detection list equality.
3. **Trivial Protocol & Backpressure Stress-Testing:**  
   Injecting 30–40% randomized AXI4-Stream `tready` stalls takes 3 lines of Python (`dut.m_axis_tready.value = 1 if rng.random() > 0.35 else 0`), catching pipeline bubble, skid-buffer, and `TLAST` alignment bugs before synthesis.
4. **18×–50× Faster Inner Loop vs. Vivado:**  
   Catching a bug in `make lint` (`0.25 s`) + `make sim-radar` (`1.04 s` warm / `14.1 s` cold) avoids burning **4.5 minutes** (`270 s`) on a Vivado Stage 1 bitstream build or **110 s** on Vitis firmware rebuilds, and requires **~0.8 GB** of open-source tooling (runs anywhere in headless CI/CD without Vivado or a physical board).
5. **Software-Grade Test Orchestration (`pytest`):**  
   Standard `pytest` discovery, parameterization, fixture reuse, JUnit XML logs, and clean exit codes integrate natively into Makefiles and GitHub Actions.

### Honest Limitations & Real Blindspots We Encountered

> [!WARNING]
> **Real Postmortem — Bug #03 ([bug03_36bit_split_reg_tear.html](../studies/bugs/bug03_36bit_split_reg_tear.html)):**  
> Cocotb is only as realistic as the stimulus you write. In `test_stage1_axis.py`, our AXI-Lite helper issued `axil_write(0x94)` and `axil_write(0x98)` back-to-back (`~100 ns` apart, less than 1 physics tick) and only tested `+100 °/s`. On live silicon, Gigabit Ethernet UDP writes took `~0.34 ms` (~586 Turbo ticks) between `lo` and `hi`—so crossing `0 °/s` tore the 36-bit two's-complement register to `±139,882 °/s`, exploding `st_vib` RMS to **`49,037 °/s`**!  
> **Lesson codified in [AGENTS.md](../AGENTS.md):** Every cocotb test touching a `>32`-bit AXI-Lite register must explicitly test `+LSB ↔ −LSB` sign crossings with `≥2` physics ticks inserted *between* the `lo` and `hi` writes.

Other technical tradeoffs:
- **VPI Per-Cycle Overhead on Long Simulations:** Every `await RisingEdge(dut.clk)` crosses the C++↔Python VPI boundary, capping throughput at **~23k–39k clock-edges/s**. That is instant for `<100k`-cycle DSP bursts (`0.03–0.5 s`), but slow for multi-million-cycle closed-loop settles (`test_mems_closed_loop.py` hits `5.85M` clocks ≈ `150 s`). *Mitigation:* await coarser hardware strobes (`await RisingEdge(dut.tick_pulse)` / `step_done`) and set `always=False` in `runner.build()`.
- **2-State Semantics with Verilator:** Verilator simulates 2-state logic (`0`/`1`), so it won't catch uninitialized `X`-propagation bugs unless paired with `--x-initial unique` or an occasional 4-state simulator run.
- **No Encrypted Vendor IP or Timing Closure:** Cocotb verifies *cycle-accurate functional behavior*, not `XCZU1CG` routing delays (`WNS`) or BRAM inference failures. Always pair it with Vivado Out-of-Context (OOC) synthesis (see [FPGA_GETTING_STARTED.md](FPGA_GETTING_STARTED.md)).

---

## 4. Why Cocotb Is a Major Advantage Specifically for AI Coding

Using cocotb + Verilator is a **structural force multiplier for AI coding agents** writing and optimizing FPGA RTL:

1. **Massive Language-Model Fluency Gap (Python vs. SV Testbenches / UVM):**  
   Frontier LLMs have orders of magnitude more high-quality training signal in **Python (`async`/`await`, `numpy`, `pytest`)** than in SystemVerilog verification constructs (virtual interfaces, clocking blocks, UVM factory overrides, `uvm_tlm_analysis_fifo`). Asking an AI to write a cocotb testbench yields clean, idiomatic, runnable Python on the first try.
2. **Independent Mathematical Oracles Prevent "Self-Consistent Hallucinations":**  
   In pure Verilog testbenches, an AI often writes buggy RTL and a matching buggy hex-vector testbench that both agree. With cocotb, assertions run directly against **independent scientific libraries** (`np.fft.fft2`, `math.sin(Ag * omega * t)`, closed-form Q-decay, or an integer reference model)—so the AI cannot accidentally agree with its own RTL bug.
3. **Autonomous Closed-Loop Verification in Seconds (No Human Waveform Eyeballing):**  
   ```mermaid
   flowchart LR
       A["AI Edits SystemVerilog RTL"] --> B["make lint (0.25 s)"]
       B -->|"0 warnings"| C["make sim-target (1–14 s)"]
       B -->|"Verilator -Wall error"| A
       C -->|"Exact stdout metrics + pytest exit code"| D{"SFDR / SQNR / 0-LSB Pass?"}
       D -->|"FAIL + exact bin/LSB diff"| A
       D -->|"PASS"| E["Vivado OOC / Bitstream Closure"]
   ```
   When a test fails, cocotb returns structured text diagnostics (`Measured SFDR = 71.2 dBc` or `RTL dets != REF dets at range_bin=18`), letting an AI agent pinpoint sign-extension, rounding, or pipeline-delay bugs autonomously in 1–2 turns.
4. **High-Confidence Aggressive Refactoring (Proven in Our Git History):**  
   Commit `0cc0adf` (`Stage 1 200 MHz 3-axis DRG Triad + MM2S DMA bridge & Stage 2 200 MHz Radar RTL`) changed **`+2,454 / −1,231` lines** across **12 SystemVerilog modules** while requiring only **`+19` lines** in [test_nco.py](../sim/test_nco.py) and **`+113` lines** in [test_stage1_axis.py](../sim/test_stage1_axis.py) (and zero edits to [test_radar_rdm_cfar.py](../sim/test_radar_rdm_cfar.py) to verify the 7.26× radar speedup remained `0-LSB` bit-exact).
5. **Context-Window Efficiency:**  
   Our entire 7-file cocotb suite is **`2,043` lines** verifying **`4,489` lines** of RTL (`~0.45:1` test-to-RTL ratio vs. `3:1–5:1` for UVM), letting an AI hold both the RTL and its full end-to-end testbench in context simultaneously.
6. **AI-Specific Anti-Pattern to Guard Against:**  
   Because writing "happy-path" cocotb drivers is effortless for an AI, agents naturally write overly polite stimulus (`tready=1` always, back-to-back AXI writes with zero delay, positive-only inputs—how Bug #03 slipped past `test_stage1_axis.py`). Explicit adversarial rules in [AGENTS.md](../AGENTS.md) close this gap.

---

## 5. Recommended Next Upgrades for Our Cocotb Setup

1. **Event-Driven Awaits (`sim-closed-loop`: `155 s → ~5–10 s`):** Replace `await RisingEdge(dut.clk)` + `if dut.tick_pulse.value:` in [test_mems_closed_loop.py](../sim/test_mems_closed_loop.py) with `await RisingEdge(dut.tick_pulse)` / `step_done`.
2. **Incremental Builds (`always=False`) + `pytest-xdist`:** Avoid recompiling unchanged Verilator C++ binaries and run all 7 testbenches in parallel.
3. **Adopt `cocotbext-axi`:** Replace manual AXI-Lite/Stream bit-banging and gain `AxiRam` for Stage 2's 128-bit HP0 AXI4 DDR burst testing.
4. **Add Bug #03 Split-Register Sign-Crossing Regression + `WAVES=1` FST Toggle + GitHub Actions CI:** Permanently guard `>32`-bit registers, enable one-flag FST waveforms on failure, and run `make lint && make sim` on every push at zero cost.
