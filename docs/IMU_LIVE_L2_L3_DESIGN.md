# Live IMU FPGA Roadmap — Level 2 (On-Chip R5F ESKF + AI-IMU) & Level 3 (Real mikroBUS SPI IMU)

This architecture note pairs with the Level 1 live cockpit ([host/imu_live_web.py](../host/imu_live_web.py)) and details the exact resource, cycle, memory, and pinout budgets for:

- **Level 2:** Co-locating the **15-State SO(3) Error-State EKF** and **AI-IMU Adaptive-Covariance 1D-CNN** (from `/gemini/gpu-dsp-ml-lab/04_ai_imu_adaptive_eskf.py`) directly on the **500 MHz Cortex-R5F** alongside `drg_selfcal_gn.c` and `drg_tcn_comp.c`, exposed to the host via a lock-free A53↔R5F shared-DDR mailbox.
- **Level 3:** Adding a hardware-timestamped **RTL SPI Master** (`rtl/robotics_io/sv_imu_spi_master.sv`) wired to the ZUBoard 1CG's native **MikroE Click (mikroBUS)** socket for real physical 6-DOF MEMS IMU bring-up and live digital-twin vs. physical-silicon comparison.

---

## 1. Level 2 Design — Cortex-R5F ESKF + AI-IMU 1D-CNN Co-Location

### 1.1 Measured Baseline Footprint (`sw/build/ws_stage1_mems/r5f_realtime`)

From `size` / `readelf -l` and `lscript.ld` on the signed-off Stage 1 v4 R5F image (`r5f_realtime.elf`, Vitis 2024.2 `-O2`, zero `libm`, zero heap):

| Memory Region | Address Range | Capacity | Current Used | Free Headroom |
| :--- | :--- | ---: | ---: | ---: |
| **R5F ATCM** (`psu_r5_0_atcm_MEM_0`) | `0x0000_0000 .. 0x0000_FFFF` | `64 KB` | `2.0 KB` (`.vectors`, `.bootdata`) | **`62.0 KB` (zero-wait-state)** |
| **R5F BTCM** (`psu_r5_0_btcm_MEM_0`) | `0x0002_0000 .. 0x0002_FFFF` | `64 KB` | `0 KB` | **`64.0 KB` (zero-wait-state)** |
| **R5F LPDDR4** (`psu_ddr_0`) | `0x3000_0000 .. 0x3FEF_FFFF` | `255 MB` | `268.9 KB` (`text+rodata=152.4 KB`, `data=0.6 KB`, `bss=122.3 KB`) | **`254.7 MB` (99.89% free)** |
| **Shared A53↔R5F Mailbox** (proposed) | `0x3FE0_0000 .. 0x3FE0_FFFF` | `64 KB` | `0 KB` (mirrors Stage 2 `radar_track_mailbox.h`) | **`64 KB` non-cacheable** |

**Memory verdict:** Memory is **not** a constraint. Even placing all ESKF state/covariance matrices (`~6 KB`), the 64-sample IMU sliding ring buffer (`8 ch × 64 × 2 B = 1 KB`), and the entire quantized INT8 AI-IMU 1D-CNN weights (`81.5 KB` for full `H=48`, or `21.1 KB` for compact `H=24`) into **ATCM + BTCM** leaves `> 40 KB` of zero-wait-state TCM free (or keeps weights in cached DDR + activations/ESKF hot data in BTCM).

---

### 1.2 Exact Cortex-R5F 1 kHz Cycle & WCET Budget (500 MHz, VFPv3-D16 + ARMv7-R DSP)

Measured Stage 1 v4 silicon baseline (1 ms = `1,000 µs` = `500,000` R5F cycles hard deadline):

- **Existing Autonomous SelfCal+GN + 8-Stage Time-Sliced INT8 Gyro TCN (`drg_tcn_comp_tick_1khz_sliced`):**
  - Peak WCET measured on live silicon: **`356–385 µs`** (1 TCN residual block per 1 ms tick across 8 ticks of each 200-tick 5 Hz window).
  - Remaining hard real-time headroom inside the 1 ms tick: **`615–644 µs`** (`~307,500` R5F cycles/tick).

Now budget the two Level 2 additions on top of that `615 µs` headroom:

#### A. 15-State Quaternion SO(3) Error-State EKF (`float64` nominal + `float32` covariance)
- **Rates:**
  - Strapdown nominal propagation (`p, v, q`) runs at **100 Hz** (every 10th 1 ms tick; `~120` FLOPs → **`< 2 µs`**).
  - Covariance propagation (`P = F P F^T + Q`) exploits the sparse `3×3` block structure of `F` (only 6 non-zero off-diagonal `3×3` blocks out of 25!) instead of naive dense `15×15` matmul (`~2,100` FLOPs vs `6,750` dense): **`~18–25 µs`** in `float32` (or `~35 µs` in `float64`) on R5F VFPv3-D16 with `-O2 -mfpu=vfpv3-d16`.
  - 3-DOF Measurement Update (`NHC / ZUPT / GNSS / Baro`, Joseph-form `I - KH` + `3×3` Cholesky inverse) runs at **10–20 Hz** (every 50–100 ms): `~4,800` FLOPs → **`~45–65 µs`** on the single tick where an update fires.
  - **Combined ESKF peak tick cost:** **`~75–90 µs`** (and **only on 100 Hz / 20 Hz ticks**, staggered off the 8 TCN ticks!).

#### B. AI-IMU Adaptive-Covariance 1D-CNN (`AIIMUAdapterNet`)
From exact layer inspection of `/gemini/gpu-dsp-ml-lab/04_ai_imu_adaptive_eskf.py` (`in_ch=8`, `L=64` window at `100 Hz`, stride `5` = `20 Hz` adaptive update rate, 50 ms period):

| Variant | Weights (INT8, BN-folded) | Full-Window MACs (`L=64`) | **Causal Incremental MACs** (1 new timestep) | 500 MHz R5F Time @ 20 Hz (per 50 ms window) |
| :--- | ---: | ---: | ---: | :--- |
| **Full `H=48` (naive full-window recompute)** | `81.5 KB` | `3,542,496` | — | `~14–22 ms` (requires slicing across 40 ticks → `~350–550 µs/tick`, tight!) |
| **Full `H=48` (causal dilated ring buffer — Recommended)** | **`81.5 KB`** | — | **`54,912` conv + `28,128` MLP = `83,040`** | **`5 × 54,912 + 28,128 = 302,688` MACs / 50 ms → `~1.5–2.2 ms` total!** |
| **Compact `H=24` (causal dilated ring buffer)** | **`21.1 KB`** | `916,464` | **`21,360`** | **`~0.40–0.55 ms` total / 50 ms!** |

**Key architectural insight (same breakthrough that made `zu1cg_gyro_tcn` drop 7×):**
1. Convert the 4 Conv1d layers of `AIIMUAdapterNet` from centered symmetric padding (`padding=d*(k-1)/2`) to **strictly causal dilated ring-buffer convolutions** (identical to `zu1cg_gyro_tcn.c`).
2. Every **10 ms** (100 Hz IMU sample), compute **only 1 new output column** across the 4 conv layers (`54,912` INT8×INT16 MACs for full `H=48`, or `14,208` MACs for `H=24`), updating a rolling `64`-slot average/max/recent pool ring.
3. Spread those 4 conv layers across **4 consecutive 1 ms ticks** (`L1: 1,920`, `L2: 11,520`, `L3: 13,824`, `L4: 27,648` MACs) using ARMv7-R `SMLAD` / `SMLABB` or pure C99 `-O2` unrolled loops (`~3–6 cycles/MAC`):
   - Peak single-tick cost for `H=48` (`L4`, 27,648 MACs): **`~165–220 µs`**.
   - Every **50 ms** (20 Hz), run the `288→96→5` MLP head (`28,128` MACs) on tick 5: **`~170–225 µs`**.
   - **Never collide with `drg_tcn_comp`!** `drg_tcn_comp` uses only **8 ticks out of every 200 ticks** (ticks `0..7` of each 200 ms cycle). Scheduling the ESKF + causal AI-IMU slices on ticks `1, 2, 3, 4, 5` of every 10-tick window — and deferring the 1-tick overlap on tick `0` by 1 ms — keeps **aggregate peak WCET ≤ `420 µs`** (**> 58% idle headroom** inside the `1,000 µs` 1 kHz deadline)!

### 1.3 Combined R5F Schedule & A53↔R5F Shared-RAM Mailbox (`imu_nav_mailbox.h`)

| 1 ms Tick Phase (mod 10) | Active Tasks | Est. WCET (`µs`) | Margin to `1,000 µs` |
| :--- | :--- | ---: | ---: |
| `tick % 200 in 0..7` | `drg_selfcal_step` + `drg_tcn_comp` slice (`1/8`) | `356–385 µs` | **`+615 µs`** |
| `tick % 10 == 8` (100 Hz) | 15-State SO(3) ESKF Propagate + Aiding Update (20 Hz) | `~85 µs` | **`+915 µs`** |
| `tick % 10 == 9` (100 Hz) | AI-IMU Conv1d `L1 + L2` (`13.4k` MACs, causal 1-step) | `~105 µs` | **`+895 µs`** |
| `tick % 10 == 0` (when not TCN) | AI-IMU Conv1d `L3` (`13.8k` MACs) | `~110 µs` | **`+890 µs`** |
| `tick % 10 == 1` (when not TCN) | AI-IMU Conv1d `L4` (`27.6k` MACs) | `~215 µs` | **`+785 µs`** |
| `tick % 50 == 12` (20 Hz) | AI-IMU MLP Head (`28.1k` MACs) → update `Q/R/p_zupt` | `~220 µs` | **`+780 µs`** |

- **Lock-free A53↔R5F Mailbox (`0x3FE0_0000`, 64-byte cache-line aligned, seq-counter guarded):**
  - **Input slot (A53 → R5F, written by UDP command `CMD_IMU_STEP` or PL SPI DMA):** 3-axis accel `f_b[3]`, optional GNSS `p_gnss[3]` + valid bit, `v_odo`, `alt_baro`, filter mode flags.
  - **Output slot (R5F → A53, read by `CMD_IMU_STATE`):** `p[3]`, `v[3]`, `q[4]`, `bg[3]`, `ba[3]`, `diag(P)[15]`, `tcn_mdph`, `q_mult`, `r_mult`, `p_zupt`, `r5f_max_us`, `seq`.
  - This brings Stage 1 IMU into **100% architectural parity with Stage 2 Radar**: PL executes resonator physics + inner loops, R5F executes SelfCal + INT8 TCN + INT8 AI-IMU + 15-state ESKF, and the Linux host only renders the Plotly.js cockpit.

---

## 2. Level 3 Exploration — Real Physical IMU via MikroE Click (mikroBUS) & RTL SPI Master

### 2.1 Exact ZUBoard 1CG MikroE Click Pinout (`hw/board_files/zub1cg/1.0/part0_pins.xml`)

Verified directly from Avnet's official `zub1cg` Vivado board definition (`part0_pins.xml` + `board.xml`):

| Signal Name (`part0_pins.xml`) | Package Pin | IOSTANDARD | mikroBUS Function | Role in Level 3 IMU Bring-Up |
| :--- | :---: | :---: | :---: | :--- |
| `HD_CLICK_SCK_1V8` | **`F6`** | `LVCMOS18` | `SCK` | SPI Master Clock (up to `10–24 MHz`, CPOL=1/CPHA=1 or Mode 0) |
| `HD_CLICK_MOSI_1V8` | **`E5`** | `LVCMOS18` | `MOSI` (`SDI`) | SPI Master Out → IMU Register Config / Burst Read Cmd |
| `HD_CLICK_MISO_1V8` | **`E6`** | `LVCMOS18` | `MISO` (`SDO`) | IMU Burst Read Data (14 bytes: Temp + Accel XYZ + Gyro XYZ) |
| `HD_CLICK_CS0_1V8` | **`G7`** | `LVCMOS18` | `CS` | Active-low Chip Select for 6-DOF IMU Click |
| `HD_CLICK_CS1_AN_1V8` | **`G5`** | `LVCMOS18` | `AN` / `CS1` | Optional 2nd SPI CS (e.g., Barometer / Mag) or Aux GPIO |
| `HD_CLICK_INT_1V8` | **`E8`** | `LVCMOS18` | `INT` | **IMU Hardware Data-Ready (`DRDY`) Edge Trigger!** |
| `HD_CLICK_RST_1V8` | **`D8`** | `LVCMOS18` | `RST` | Hardware Reset / Sync output |
| `HD_CLICK_PWM_1V8` | **`G6`** | `LVCMOS18` | `PWM` | Optional `FSYNC` / external camera-IMU trigger pulse |
| `HD_CLICK_SCL_1V8` / `SDA_1V8` | **`F8` / `F7`** | `LVCMOS18` | `I2C` | Optional secondary sensor (magnetometer/baro) |
| `HD_CLICK_TX_1V8` / `RX_1V8` | **`D6` / `D7`** | `LVCMOS18` | `UART` | Optional GNSS Click / NMEA input |

> **Hardware Voltage Note (Verified):** All 12 `HD_CLICK_*_1V8` pins sit on an XCZU1CG **1.8 V HD I/O bank** (`LVCMOS18` in XDC) and route through the ZUBoard's onboard 1.8 V ↔ 3.3 V bidirectional level translators to the physical 3.3 V / 5 V mikroBUS Click socket. **Never** set `LVCMOS33` on these pins in XDC — always keep `LVCMOS18`.

### 2.2 Recommended Physical Click Boards (~$19–$29, Zero Soldering)

1. **MikroE 6DOF IMU 14 Click (TDK InvenSense `ICM-42688-P` — Top Recommendation):**
   - SPI clock up to `24 MHz`, `20-bit` high-resolution FIFO mode, ultra-low gyro noise (`2.8 mdps/√Hz`), hardware `INT1` DRDY + `FSYNC` camera sync pin, on-die temperature sensor (`16-bit`), native 3.3 V mikroBUS.
   - Single **15-byte SPI burst read** starting at `TEMP_DATA1` (`0x1D | 0x80` = `0x9D`) captures `[Temp, Ax, Ay, Az, Gx, Gy, Gz]` in **`~12 µs` @ 10 MHz SPI**!
2. **MikroE 6DOF IMU 11 Click (ST `LSM6DSO` / `ISM330DHCX`):**
   - `10 MHz` SPI, industrial temperature grade (`ISM330DHCX`), 14-byte auto-increment burst read from `OUT_TEMP_L` (`0x20 | 0x80`).

### 2.3 RTL Timestamped SPI Master (`rtl/robotics_io/sv_imu_spi_master.sv`)

Why put the IMU SPI master in **PL SystemVerilog** instead of PS `AXI Quad SPI` polling?
- **Sub-10 ns Hardware Timestamping:** On the rising edge of `HD_CLICK_INT_1V8` (`DRDY`, 2-FF synchronized into `aclk`), a free-running 64-bit PL cycle counter latches `t_drdy_ns` with **5 ns resolution** (`200 MHz`) and immediately initiates an autonomous 15-byte SPI burst read with **zero CPU interrupt jitter**.
- **Dual-Mode Architecture (Live Sensor vs. Digital Twin):**
  - PL fabric utilization of Stage 1 v4 3-Axis Triad is currently **`24,802 / 37,440` LUTs (66.2%)**, **`20,546 / 74,880` FFs (27.4%)**, **`4.5 / 108` BRAM (4.2%)**, and **`174 / 216` DSP48E2 (80.6%)**.
  - `sv_imu_spi_master.sv` requires **`~350 LUTs`, `~420 FFs`, `0 DSP48E2`, `0.5 BRAM`** (`< 1%` LUTs) — it fits **directly alongside the 3-Axis MEMS DRG Triad in the same bitstream**!
- **Register & Stream Interface (`BASEADDR = 0x8002_0000`, 64-byte AXI4-Lite + optional AXI4-Stream):**
  - `0x00 CTRL`: `[0] en`, `[1] auto_burst_on_drdy`, `[2] cpol`, `[3] cpha`, `[15:8] clk_div`, `[23:16] burst_start_reg` (`0x9D` for ICM-42688-P).
  - `0x04 TX_CMD` / `0x08 RX_DATA`: Manual single-byte SPI register read/write for init (`WHO_AM_I = 0x47`, ODR = `1 kHz`, ±2000 dps / ±16g).
  - `0x10..0x24 LATEST_SAMPLE` (shadow-latched atomically on burst completion — zero split-word tear!): `ts_lo`, `ts_hi`, `{temp_i16, ax_i16}`, `{ay_i16, az_i16}`, `{gx_i16, gy_i16}`, `{gz_i16, seq_u16}`.
  - `DRDY_DONE` IRQ → Cortex-R5F GIC (or 1 kHz deterministic poll of `seq_u16`) feeds the exact same **Level 2 R5F 15-State ESKF + AI-IMU 1D-CNN** and streams live physical IMU frames to **Level 1 (`host/imu_live_web.py`)** via `--source click-spi`!

### 2.4 Recommended Bring-Up Order

1. **Today (Done):** Level 1 (`host/imu_live_web.py`) running live on Stage 1 v4 3-Axis Triad (`0x5A550104`).
2. **Next Sprint (Software-Only, 0 Vivado Rebuilds):** Implement Level 2 (`sw/common/imu_nav_mailbox.h` + `sw/r5f_realtime/src/so3_eskf.c` + causal `ai_imu_cnn.c` + `CMD_IMU_STEP`/`CMD_IMU_STATE` in `a53_net_bridge`), verify bit-exact parity against `04_ai_imu_adaptive_eskf.py` and `verify_hil_imu_missions.py`, and point `imu_live_web.py --filter-mode r5f_eskf` at the live R5F mailbox.
3. **Hardware Sprint (~$29 Click Board + 1 Vivado Build):** Plug in **6DOF IMU 14 Click (`ICM-42688-P`)**, add `rtl/robotics_io/sv_imu_spi_master.sv` + `cocotb` Verilator SPI slave testbench, constrain the 6 `HD_CLICK_*_1V8` pins (`LVCMOS18`), and stream live desk/vehicle motion directly into the Level 2 R5F ESKF + Level 1 web cockpit.
