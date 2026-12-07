# Moving-Platform Radar & Coupled IMU Simulation Architecture (Stages A–C)

This document specifies the unified moving-platform radar + IMU physics architecture that scales **RadarHOOTL** (`zub1cg-dsp-lab`) from today's stationary real-DEM testbench across all five platform regimes:

1. **Automotive / Truck-Mounted Long-Range Radar + IMU** (`15–35 m/s`, `1g` road vibration, 2-ray multipath — primary hardware sim-to-real anchor)
2. **Airplane / Fighter-Jet Look-Down Radar** (`200–600 m/s`, `6–9g`, mainlobe/sidelobe clutter ridge, altitude line, STAP/DPCA)
3. **LEO Satellite / Spaceborne Radar + IMU** (`~7.58 km/s`, `0g` free-fall, WGS84/$J_2$ + Earth rotation, RCM range walk, tumbling RSO micro-Doppler / SAR-GMTI — primary orbital anchor)
4. **Rocket Boost–Coast–Reentry** (`1–7 km/s`, `3–15g`, quadratic phase / Doppler chirp de-chirping, IMU g-sensitivity)
5. **Terminal Seeker** (`1–3 km/s`, high-G endgame, radome boresight error slope, multi-scatterer glint, decoys)

---

## 0. Signal Chain Breakout: Simulated Physics vs. Simulated Hardware vs. Live FPGA Silicon

```mermaid
flowchart LR
    subgraph PHYS["1. Simulated Physics (Host Python)"]
        direction TB
        P1["3D ECI/ECEF Kinematics & 4/3-Earth LOS<br/>(moving_platform.py / eval_simulated_aircraft)"]
        P2["Ku-Band 2x2 Array Pattern & Scan Loss<br/>(cos^1.3 theta, monopulse noise, 4-subarray DPCA/STAP)"]
        P3["SRTM DEM Terrain Clutter & Grazing<br/>(realistic_clutter.py / clutter_sites.py)"]
    end

    subgraph SIMHW["2. Simulated Hardware / Digital Twin"]
        direction TB
        H1["Baseband Q1.15 I/Q Synth<br/>(sv_radar_echo_gen or MM2S DMA)"]
        H2["Offline Digital Twin (--mock)<br/>(radar_dsp_fixed.py + C99 r5f_tracker_bridge.py)"]
    end

    subgraph PL["3. Live FPGA PL Silicon (XCZU1CG, 150/200 MHz, II=1)"]
        direction LR
        F1["Range Hann + R2SDF FFT<br/>(sv_fft_radix2, N=256)"]
        F2["Ping-Pong BRAM Corner-Turn<br/>+ 3-Pulse MTI (0 DSP)"]
        F3["Doppler Hann + R2SDF FFT<br/>(sv_fft_radix2, M=64)"]
        F4["Mag^2 + 2D CFAR + 3x3 NMS<br/>(sv_ca_cfar_2d + sv_sync_fifo)"]
        F5["Co-Hosted HLS Neural TBD<br/>(tbd_2p1d_0 INT8 on HP1)"]
        F1 --> F2 --> F3 --> F4
    end

    subgraph PS["4. Live PS Real-Time Silicon (R5F + A53)"]
        direction TB
        S1["Cortex-R5F (500 MHz)<br/>CFAR Cluster -> Hungarian GNN -> Split-KalmanNet + IMM-CV/CA"]
        S2["Shared DDR4 Seqlock IPC (0x3FE0_0000)<br/>-> Cortex-A53 lwIP UDP Bridge (:5000)"]
        S1 --> S2
    end

    P1 --> H1
    P2 --> H1
    P3 --> H1
    H1 -- "Q1.15 I/Q" --> F1
    F4 -- "AXI-Lite FIFO" --> S1
    F4 -- "HP0 RDM DMA" --> S2
    F5 -- "TBD Logits" --> S1

    classDef physStyle fill:#FAF6FC,stroke:#7A4B94,color:#5B2C78,stroke-width:1.5px
    classDef simHwStyle fill:#FEF8F5,stroke:#C84B28,color:#9A3412,stroke-width:1.5px
    classDef plStyle fill:#EDF9F4,stroke:#157F5B,color:#0F6447,stroke-width:1.6px
    classDef psStyle fill:#EFF5FC,stroke:#1E4D8C,color:#1E4D8C,stroke-width:1.6px

    class P1,P2,P3 physStyle
    class H1,H2 simHwStyle
    class F1,F2,F3,F4,F5 plStyle
    class S1,S2 psStyle
```

---

## 1. Non-Negotiable Physics & Precision Invariants

### 1.1 Epoch-Aware `float64` ECI ↔ ECEF Truth Engine
- **Reference Frames:**
  - **ECI (J2000 / GCRS):** Inertial frame for orbital ($J_2$ + WGS84 central gravity) and ballistic/boost propagation.
  - **ECEF (WGS84):** Earth-fixed frame rotating at $\omega_\oplus = 7.2921150 \times 10^{-5}\text{ rad/s}$ ($\mathbf{R}_{e/i}(t) = \mathbf{R}_z(\theta_{\text{GMST}}(t_0) + \omega_\oplus (t - t_0))$).
  - **NED / Local Horizon:** Ground-relative frame at ownship geodetic $(\phi, \lambda, h)$ for DEM terrain lookups and Az/El above horizon.
  - **Body / Array Frame ($b$, $a$):** Ownship body frame related to the radar array by fixed mounting boresight tilt (`mech_tilt_deg = +0.2°`), misalignment $\delta\boldsymbol{\theta}_{\text{mount}}$, and lever arm $\mathbf{r}_{\text{lever}}^b$.
- **Exact Inertial Specific Force & Angular Rate:**
  - Gyro measures true inertial body rate including Earth rotation: $\boldsymbol{\omega}_{i/b}^b$.
  - Accelerometer measures non-gravitational specific force:
    $$\mathbf{f}_b = \mathbf{R}_{b/i}\bigl(\mathbf{a}_i - \mathbf{g}_i(\mathbf{r}_i)\bigr)$$
    yielding $\|\mathbf{f}_b\| \approx 0\text{ m/s}^2$ in LEO free-fall (`0g`) and $\|\mathbf{f}_b\| \approx 9.81\text{ m/s}^2$ on a truck (`1g`) without special-case hacks.
- **Continuous Trajectory Evaluation (`float64`):**
  - Every actor (`Ownship`, `Target`, `Scatterer`) exposes an exact continuous state sampler `sample(t_s) -> KinematicState64` (analytic / RK4-$J_2$ / cubic Hermite spline) so kHz-PRF radar pulses and 400–1000 Hz IMUs sample exact kinematics without finite-difference artifacts.
  - Slant range $R_k(t_m)$ and carrier phase $\phi_k(t_m) = -4\pi R_k(t_m)/\lambda$ remain strictly **`float64`** until quantization to Q1.15 / `complex64` at the ADC or ML dataloader boundary (avoiding stop-and-hop breakdown at orbital/missile speeds).

---

## 2. Layered Run Bundle Schema (L0–L4)

Decouples high-throughput headless ML/eval generation from interactive visual replay and FPGA HOOTL streaming.

| Layer | File / Format | Contents | Purpose |
| :--- | :--- | :--- | :--- |
| **L0 — Truth** | `l0_truth.parquet` + `manifest.json` | Epoch UTC, `float64` ownship & target ECI/ECEF pose/vel/acc, per-scatterer states, true `(R, v_r, Az, El, SNR)`, occlusion/eclipse flags, true IMU bias & misalignment | Exact ground truth for training labels & forensic KPI scoring |
| **L1 — Raw Physics** | `l1_radar_iq.npz` / `l1_imu.parquet` | Coherent per-pulse baseband I/Q (`N_ch × N_r × M`), raw IMU specific force & angular rate (ARW, BI, RRW, scale factor, g-sensitivity, vibration PSD), clock jitter | Canonical physics floor — never boxes in future DSP or neural algorithms |
| **L2 — Signal Products** | `l2_products.npz` | Range-Doppler Maps (RDMs), Range-Angle-Doppler cubes, IMU-MoComp/STAP residuals, 2D CFAR & Clutter-Map detections, pre-integrated IMU factors | Fast swappable input for classical/hybrid/neural detectors & trackers |
| **L3 — Algorithm Outputs** | `l3_tracks.parquet` | Unwrapped 3D tracks, covariances, IMM mode probs, ESKF/factor-graph navigation states, neural TBD logits | Direct A/B comparison across algorithms on identical L1 stimulus |
| **L4 — CONOPS & Cal KPIs** | `l4_metrics.json` | Track custody %, time-to-first-track, max effective range, 3D RMSE / p95 / p99 tail risk, geolocation CEP, GPS-denied drift, NEES / NIS / NLL calibration | Quantitative sensor trade studies & publish-gate verification |

---

## 3. Datasheet `SensorCard` & Coupled Mounting Rig Schema

Hardware swaps (e.g., low-cost MEMS + ML tracker vs. tactical FOG + classical tracker) are driven purely by declarative `SensorCard` configs:

```json
{
  "card_id": "truck_mounted_lrr_v1",
  "platform_regime": "truck_mounted",
  "radar": {
    "fc_ghz": 16.5,
    "pt_w": 6000.0,
    "g_tx_dbi": 34.5,
    "g_rx_dbi": 34.5,
    "nf_db": 3.5,
    "loss_sys_db": 4.5,
    "az_bw_deg": 4.6,
    "el_bw_deg": 4.6,
    "scan_loss_exp": 1.3,
    "n_rx_channels": 1,
    "subarray_spacing_m": 0.045,
    "lo_pn_10khz_dbc_hz": -92.0,
    "adc_bits": 16
  },
  "imu": {
    "grade": "industrial_mems",
    "rate_hz": 400.0,
    "gyro_arw_deg_rt_hr": 0.15,
    "gyro_bi_deg_hr": 5.0,
    "gyro_g_sens_deg_hr_per_g": 1.5,
    "accel_vrw_mps_rt_hr": 0.05,
    "accel_bi_mg": 0.5,
    "vel_aid_sigma_mps": 0.35
  },
  "mount_rig": {
    "lever_arm_b_m": [0.0, 1.4, 2.6],
    "mech_tilt_deg": 0.2,
    "boresight_misalign_deg": [0.05, -0.04, 0.08],
    "clock_skew_ms": 0.15,
    "vib_psd_g2_hz": 0.008,
    "sway_mps": 0.42
  }
}
```

---

## 4. Phased Implementation Roadmap (Stages A–C)

### Stage A — Moving Ownship, Angle-Doppler Clutter Ridge & IMU MoComp (Implemented Now)
- **`model/moving_platform.py`:** `float64` ECI↔ECEF + WGS84/$J_2$ kinematic propagator, 4 platform `SensorCard`s (`stationary`, `truck_mounted`, `fighter_lookdown`, `leo_satellite`), and 3 IMU grades (`tactical_fog`, `industrial_mems`, `consumer_mems`).
- **Moving-Platform Clutter Physics:**
  - Exact ownship look-direction mainlobe clutter shift $v_{\text{MLC}} = v_p \cos\psi_0$ and finite-beamwidth MLC spread $\Delta v_{\text{MLC}} \approx v_p \sin\psi_0 \cdot \theta_{3\text{dB}}$.
  - Sidelobe clutter (SLC) spanning $[-v_p, +v_p]$ with range-dependent depression angle $\cos\phi(R)$, folded modulo $\pm v_{ua}$ at the active PRF.
  - Nadir **altitude-line return** at $R = h_{\text{AGL}}$, `2-ray road multipath` on truck-mounted, and **tumbling RSO multi-scatterer micro-Doppler** + **RCM range-walk rate** on LEO satellite.
- **Coherent IMU-Aided Motion Compensation (TACCAR / MoComp):**
  - Uses noisy IMU-estimated ownship velocity $\hat{v}_{\text{MLC}} = v_{\text{MLC}} + \epsilon_{\text{IMU}}$ to apply per-pulse phase compensation $\exp(-j\frac{4\pi}{\lambda}\hat{v}_{\text{MLC}} t_m)$ before MTI/Doppler FFT, pulling the shifted clutter ridge back into the `0 m/s` MTI/Zoner notch (while revealing MEMS vs. Tactical IMU residual clutter spread!).

### Stage B — Multi-Channel Array (DPCA / STAP) & Within-CPI Range-Cell Migration (RCM)
- Upgrade `n_rx_channels` from `1` to `4–8` spatial subarrays spaced by $d_x$ along the velocity vector; synthesize exact space-time steering vectors $\mathbf{a}(\theta, f_d)$ for every clutter patch.
- Add **DPCA** (pulse-pair displaced phase center) and **2D STAP** (diagonal-loaded SMI / reduced-rank clutter covariance inversion) so targets hiding inside sidelobe or mainlobe clutter ridges become detectable.
- Add exact within-CPI **Keystone / per-pulse fast-time phase resampling** and **IMU-aided quadratic acceleration de-chirp** for LEO satellite (`7.58 km/s`) and Rocket Boost (`3–15g`).

### Stage C — Multi-Scatterer Rigid Bodies, Seeker Physics & Headless ML Pipeline
- Replace single-point RCS targets with $1\text{–}N$ body-frame scatterers (aspect-dependent RCS, tumbling RSO ISAR/micro-Doppler, terminal angular/range glint, chaff/decoys).
- Add **radome boresight error slope (BES)** coupling missile body pitch/yaw into false monopulse LOS rates, plus decoupled headless **L0–L4 Run Bundle** generation for large-scale hybrid/neural tracker & TBD training.
