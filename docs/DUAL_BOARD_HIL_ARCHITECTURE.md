# Dual-Board FPGA HIL Architecture, Wire-Link Spec & Tiled 2048×1024 DDR Corner-Turn

This document specifies the complete engineering blueprint for splitting `zub1cg-dsp-lab` across two independent FPGA boards (**Board A = Real-Time World / Plant**, **Board B = System Under Test / DSP + INT8 ML Tracker**):

1. **Inter-FPGA 2-Bit SDR Wire-Link RTL Spec** (`rtl/common/sv_hil_wire_link.sv`, `rtl/common/sv_async_fifo.sv`)
2. **Tiled DDR 2048×1024 Corner-Turn Architecture** (Kria KV260 vs. ZUBoard 1CG)
3. **Stage 1 / Stage 2 Dual-Board Software & Telemetry Split**

---

## 1. Inter-FPGA 2-Bit SDR Wire-Link Specification

### 1.1 Physical Pinout (8 Signal Pins + Twisted GND)

Both the Avnet ZUBoard 1CG mikroBUS Click socket and the AMD Kria KV260 PMOD (`JA`) header expose 3.3 V single-ended CMOS I/O. Cross TX↔RX between Board A and Board B using short (< 8–10 cm) twisted-pair jumpers (each clock/data wire paired with GND):

| Logical Signal | Dir (Board A) | ZUBoard 1CG mikroBUS Pin | Partner ZUBoard mikroBUS | Partner KV260 PMOD (`JA`) | Notes |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `wire_tx_clk` | Out | `SCK` | `INT` (`wire_rx_clk`) | `JA[0]` | Forwarded SDR link clock |
| `wire_tx_frame` | Out | `CS` | `PWM` (`wire_rx_frame`) | `JA[1]` | Active-high 30-beat frame strobe |
| `wire_tx_data[0]` | Out | `MOSI` | `RX` (`wire_rx_data[0]`) | `JA[2]` | 2-bit SDR lane 0 |
| `wire_tx_data[1]` | Out | `TX` | `MISO` (`wire_rx_data[1]`) | `JA[3]` | 2-bit SDR lane 1 |
| `wire_rx_clk` | In | `INT` | `SCK` (`wire_tx_clk`) | `JA[4]` | Remote forwarded clock |
| `wire_rx_frame` | In | `PWM` | `CS` (`wire_tx_frame`) | `JA[5]` | Remote active-high frame strobe |
| `wire_rx_data[0]` | In | `RX` | `MOSI` (`wire_tx_data[0]`) | `JA[6]` | Remote lane 0 |
| `wire_rx_data[1]` | In | `MISO` | `TX` (`wire_tx_data[1]`) | `JA[7]` | Remote lane 1 |
| `sync_pps_pri` *(opt.)* | Out/In | `RST` | `RST` | RPi GPIO | Hardware 1-PPS / CPI-start sync |
| `GND` (×2) | Common | `GND` (both sides) | `GND` (both sides) | `JA GND` | Mandatory low-inductance return |

> **XDC Signal-Integrity Constraint (for flying jumpers):**
> Constrain all 3.3 V CMOS outputs with reduced drive strength and slow slew to suppress inductive ringing on Dupont leads:
> ```tcl
> set_property IOSTANDARD LVCMOS33 [get_ports {wire_tx_*}]
> set_property DRIVE 4             [get_ports {wire_tx_*}]
> set_property SLEW SLOW           [get_ports {wire_tx_*}]
> ```

### 1.2 60-Bit Frame Format (30 SDR Beats × 2 Bits/Beat, MSB-First)

| Beats | Bit Range | Width | Field | Stage 1 MEMS Payload (A→B / B→A) | Stage 2 Radar Return (B→A) |
| :---: | :---: | :---: | :--- | :--- | :--- |
| 0–11 | `[59:36]` | 24 b | `ch0` | `x_q22` / `u_x_k[31:8]` | Azimuth / Beam cmd |
| 12–23 | `[35:12]` | 24 b | `ch1` | `y_q22` / `u_y_k[31:8]` | PRF / Waveform mode |
| 24–25 | `[11:8]` | 4 b | `seq` | Rolling sequence `0..15` (detects drops/slips) | CPI sequence low nibble |
| 26–29 | `[7:0]` | 8 b | `crc8` | CRC-8/ATM (`0x07`, init `0x00`) over `[59:8]` | CRC-8/ATM over `[59:8]` |

- **Center-aligned physical timing:** TX updates `wire_tx_frame` and `wire_tx_data[1:0]` on the falling transition of `wire_tx_clk` (`1 → 0`), placing the receiver's rising edge (`0 → 1`) dead-center in the data eye (180° setup/hold margin).
- **Mandatory inter-frame gap:** TX enforces ≥ 1 wire clock cycle with `wire_tx_frame = 0` between frames so the receiver cleanly resets beat counters and detects truncated or overlong frames.
- **RX Clocking Trade (`RX_USE_ASYNC_FIFO` parameter):**
  - `RX_USE_ASYNC_FIFO = 1`: True source-synchronous `posedge wire_rx_clk` pushing into Gray-coded `sv_async_fifo` (runs up to 50 MHz wire clock; requires a clock-capable pin or `CLOCK_DEDICATED_ROUTE FALSE`).
  - `RX_USE_ASYNC_FIFO = 0`: 100 MHz 2-FF oversampled rising-edge detector feeding the same elastic FIFO (works on *any* non-GC mikroBUS or PMOD GPIO pin up to ~16 MHz wire clock, ideal for 200 kHz MEMS HIL at 8.3–12.5 MHz).

### 1.3 Dual-Clock Elasticity & Error Policy

- **Mode 0 (`async_free_run_en = 0`, Data-Driven HIL):** Pops every valid frame immediately on arrival. Board B triggers `mems_ctrl_top.tick_en` from `rx_valid`, eliminating crystal slips entirely across arbitrary ±50 ppm crystal mismatch (leaving only ±5 ns fabric quantization jitter).
- **Mode 1 (`async_free_run_en = 1`, Free-Running Elastic Buffer):** Waits until the 16-frame async FIFO reaches `prefill_watermark` (default `8`), then pops one frame per local `rx_consume_en` tick. Underflow asserts `rx_held = 1` (Zero-Order Hold on last good `rx_ch0/rx_ch1`) and increments `rx_udf_cnt`; overflow drops the newest frame and increments `rx_ovf_cnt` + `seq_gap_cnt`.
- **CRC/Framing failure:** Corrupted frames never enter the FIFO; the receiver holds the last valid sample and increments `crc_err_cnt` or `frame_err_cnt` via CDC toggle synchronizers.

---

## 2. Tiled DDR 2048×1024 Corner-Turn Architecture (KV260 vs. ZU1CG)

### 2.1 Memory & Bandwidth Fundamentals

A canonical `2048` fast-time × `1024` slow-time complex Q1.15 CPI requires:

- **Single CPI size:** $2048 \times 1024 \times 4\text{ B} = \mathbf{8.0\text{ MB}}$
- **Ping-pong double buffer:** **16.0 MB**
- **On-chip SRAM ceiling:** ZU1CG has **0.486 MB** (108 BRAM36K, 0 URAM); Kria KV260 has **2.95 MB** (144 BRAM36K + 64 URAM288K).

Neither board fits an 8 MB corner-turn purely in on-chip SRAM—both require an **external DDR corner-turn**. A naive row-write / strided-column-read transpose stalls DRAM row buffers (8 KB stride per 4-byte beat, < 10% bus efficiency). The solution is a **tile-major DDR address layout** paired with an on-chip transpose tile buffer.

### 2.2 Tile-Major DDR Address Map (Zero Multi-Pulse Write Buffer!)

Partition the `2048` range bins into $N_T = 2048 / T_R$ vertical range strips of width $T_R$ range bins:

- **Write Phase (Range FFT → DDR via `S_AXI_HP0_FPD`):**
  1. The 2048-pt streaming Range FFT outputs one pulse (`8 KB`) into a tiny **1-row ping-pong BRAM buffer** (`2 × 8 KB = 4 BRAM36K`).
  2. The write DMA splits that row into $N_T$ contiguous AXI bursts of size $B_{\text{wr}} = 4 \cdot T_R$ bytes, writing burst `t_r` to:
     $$\text{addr}(t_r, p) = \text{BASE}_{\text{ping/pong}} + \bigl(t_r \cdot 1024 + p\bigr) \cdot (4\,T_R)$$
  3. Because every burst is 64–256 bytes aligned, DDR write efficiency exceeds **80–90%** without needing to buffer multiple pulses on-chip.

- **Read Phase (DDR → On-Chip Transpose Tile → Doppler FFT via `S_AXI_HP1_FPD`):**
  1. Once pulse `1023` finishes writing, all `1024` pulses for range strip `t_r` sit **100% contiguously in DDR** as a single linear block of size $4 \cdot T_R \cdot 1024$ bytes!
  2. The read DMA streams that entire block at **full 4 KB AXI burst speed (~95% DRAM efficiency)** into an on-chip **Ping-Pong Tile Buffer** (`2 × T_R × 1024 × 4 B`).
  3. While tile `t_r + 1` loads into bank B, the Doppler FFT reads column-major `1024`-sample vectors out of bank A at `II = 1`, feeding `Mag^2` and the 2D CA-CFAR line buffers directly.

### 2.3 Concrete Sizing Comparison: ZUBoard 1CG vs. Kria KV260

| Parameter | ZUBoard 1CG (`XCZU1CG`) | Kria KV260 (`XCK26` / ZU5-class) |
| :--- | :--- | :--- |
| **External DRAM** | 1 GB 32-bit LPDDR4 (~2.5–3.0 GB/s usable) | 4 GB 64-bit DDR4 (~12–15 GB/s usable) |
| **Chosen Range Strip Width ($T_R$)** | **16 range bins** (`128` strips/CPI) | **64 range bins** (`32` strips/CPI) |
| **DDR Write Burst Size ($4 T_R$)** | 64 B (4 beats @ 128-bit HP0) | **256 B** (16 beats @ 128-bit HP0) |
| **Contiguous DDR Read Block ($4 T_R \cdot 1024$)** | 64 KB (16× 4 KB AXI bursts) | **256 KB** (64× 4 KB AXI bursts) |
| **Ping-Pong On-Chip Tile Buffer** | 128 KB → **32 BRAM36K** (30% of chip) | 512 KB → **16 URAM288K** (25% URAM, **0 BRAM!**) |
| **Row Write Buffer + 2048/1024 FFT + CFAR** | ~28 BRAM36K, ~55 DSP48E2 | ~28 BRAM36K, ~55 DSP48E2 |
| **Streaming CPI Time (@ 100 MHz / 200 MHz)** | 20.97 ms @ 100 MHz (47.7 CPI/s) | 10.49 ms @ 200 MHz (95.4 CPI/s) |
| **Sustained DDR Bandwidth (1 ch / 3-ch Monopulse)** | 763 MB/s (~28%) / 2.29 GB/s (**saturated!**) | 1.53 GB/s (~11%) / **4.58 GB/s (~33% @ 200 MHz)** |
| **Remaining Headroom for ML Suite** | **~48 BRAM left** → fits Split-KNet (18) + TBD (21), **drops Gyro TCN (54)** | **116 BRAM + 48 URAM + 1,190 DSP left** → fits **3-ch Monopulse + Split-KNet + Multi-ROI TBD (or 1.1M Teacher) + Gyro TCN** |

### 2.4 Disjoint AXI HP-Port & DDR Memory Map (Preventing Bug #01 Collisions)

| AXI HP Port | Master / Direction | DDR Physical Window (64 B cache-aligned) | Purpose |
| :--- | :--- | :--- | :--- |
| `S_AXI_HP0_FPD` | Tile Write DMA (128-bit S2MM) | `0x2000_0000 – 0x20FF_FFFF` (16 MB Ping/Pong) | Range FFT → Tile-major CPI write |
| `S_AXI_HP1_FPD` | Tile Read DMA (128-bit MM2S) | `0x2000_0000 – 0x20FF_FFFF` (opposite bank) | Contiguous tile read → Doppler FFT |
| `S_AXI_HP2_FPD` | RDM ROI / CFAR Tap DMA | `0x2100_0000 – 0x21FF_FFFF` (16 MB Ring) | 8-CPI `64×64` ROI crops → INT8 TBD & A53 UDP |
| `M_AXI_HPM0_LPD` | A53 / R5F Control Plane | `0x8001_0000` (AXI-Lite) | Shadow-latched CSRs & sticky link/CFAR stats |
| *(Reserved)* | Cortex-A53 (`0x0000_0000–0x0FFF_FFFF`) & Cortex-R5F (`0x1000_0000–0x1FFF_FFFF`) | Strictly disjoint from PL DMA (`>= 0x2000_0000`) | Preserves Bug #01 isolation invariant |

---

## 3. Stage 1 & Stage 2 Dual-Board HIL Software & Telemetry Split

### 3.1 Network & Control Topology

Connect both boards and the Linux Host PC through an unmanaged 5-port Gigabit Ethernet switch, reusing your existing bare-metal `lwip220` UDP bridge (`sw/a53_net_bridge/src/main.c`) and [host/zuboard_client.py](file:///gemini/zub1cg-dsp-lab/host/zuboard_client.py):

- **Host Orchestrator (`192.168.1.1`):** Runs `dual_board_hil_orchestrator.py` opening two independent `ZUBoardClient` sockets:
  - `world = ZUBoardClient("192.168.1.10", port=5000)` (**Board A: World / Plant**)
  - `sut   = ZUBoardClient("192.168.1.11", port=5000)` (**Board B: System Under Test**)
- **Strict Separation Rule:** Board B **never** reads ground-truth registers from Board A over Ethernet. All sensor data and closed-loop commands travel exclusively across the physical wire link (and hardware `sync_pps_pri` line). Ethernet is strictly an out-of-band instrumentation plane for the Host PC to inject scenarios into Board A and score Board B's estimates against Board A's logged truth.

### 3.2 Stage 1 Split: Closed-Loop MEMS Gyroscope HIL

| Responsibility | Board A (`192.168.1.10` — World) | Board B (`192.168.1.11` — SUT) | Host Python Orchestrator |
| :--- | :--- | :--- | :--- |
| **PL Core** | `mems_plant_2dof` + `sv_hil_wire_link` + PRNG thermal/ADC noise | `mems_ctrl_top` (PLL/AGC/CLQ/FTR) + `sv_hil_wire_link` (+ optional INT8 Gyro TCN) | — |
| **R5F Real-Time** | Steps true angular rate $\Omega_z(t)$ & thermal drift $\Delta f_x(T)$ via atomic shadow-latch (Bug #03 safe) | Runs autonomous lock supervisor (`ACQUIRE → LOCK → FTR`) & logs `ftr_adj_out` | — |
| **Physical Wire** | Sends 24-bit `(x_q22, y_q22)` at 200 kHz–1 MHz; applies incoming `(u_x_k, u_y_k)` | Calibrates wire group delay into `drive_phi_base`; returns `(u_x_k, u_y_k)` | — |
| **UDP Telemetry** | Streams `{frame_id, true_omega_z, true_fx_hz, x_q14, y_q14, wire_stats}` | Streams `{frame_id, est_omega_z, pll_hz, clq_adj, rx_fifo_level, crc_err, udf, ovf}` | Aligns on `frame_id`; scores scale-factor linearity, phase lag, quadrature rejection (dB), ADEV, and wire BER live |

### 3.3 Stage 2 Split: Cognitive Radar & Multi-Target Tracking HIL

| Responsibility | Board A (`192.168.1.10` — World) | Board B (`192.168.1.11` — SUT) | Host Python Orchestrator |
| :--- | :--- | :--- | :--- |
| **PL Core** | `sv_radar_echo_gen` (multi-target baseband I/Q + ground clutter + jamming) | Tiled DDR 2048×1024 RDM + 2D CA/GO/SO/OS-CFAR + INT8 TBD + Split-KalmanNet | — |
| **R5F / A53** | Updates target `(range_phase, doppler_phase, rcs)` once per CPI on `sync_pps_pri` | Runs GNN/IMM or Split-KalmanNet association; chooses next-CPI PRF / beam angle | — |
| **Physical Link** | Streams baseband I/Q (GbE raw UDP or Samtec LVDS) + `sync_pps_pri` pulse | Sends closed-loop `(beam_az, prf_mode)` back to Board A over mikroBUS/PMOD wire | — |
| **UDP Telemetry** | Streams `{cpi_id, truth_targets[0..N], jammer_state, active_prf}` | Streams `{cpi_id, cfar_dets[], tracks[], roi_tbd_scores[], dwell_us}` | Joins by `cpi_id`; computes live 3D RMSE, OSPA, track custody %, Pd/Pfa, and renders truth vs. track PPI + RDM |

### 3.4 Recommended Verification Sequence (Before Buying Board #2)

1. **Verilator Dual-Clock Sim (today):** Run `.venv/bin/python -m pytest -s sim/test_hil_wire_link.py` to validate 2-bit SDR framing, CRC-8 rejection, ±50 ppm crystal drift, and elastic FIFO slip recovery.
2. **Single-Board Physical Loopback (today, $0):** Map `wire_tx_*` → `wire_rx_*` across your single ZUBoard 1CG's mikroBUS Click socket with 4 short jumpers (driven from two different MMCM clocks, e.g., 100.00 MHz vs. 99.99 MHz!) to verify real-world jumper signal integrity and eye margin before ordering Board #2.
3. **Two-Board Bring-Up:** Plug in Board #2 (ZUBoard 1CG or Kria KV260), wire the 8 twisted pairs + GND, assign `.10` and `.11`, and run the Stage 1 MEMS HIL lock test.
