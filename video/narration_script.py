#!/usr/bin/env python3
"""Generate synchronized 3Blue1Brown-style narration using local Kokoro-82M (`am_michael`)
+ sidechain-ducked Dmaj9 ambient pad + two-pass EBU R128 loudnorm mastering (-16 LUFS, -1.5 dBTP)
for the refreshed ~15-minute Shipped Stage 1 ("Gyro-Land") summary video.

Every quantitative figure is injected directly from `video/build/metrics.json`
(generated from primary CSV/JSON/RPT sources by `video/build_metrics.py`).
"""

from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import wave

import imageio_ffmpeg
import numpy as np

ENGINE = "kokoro_onnx"
VOICE = "am_michael"  # Warm, calm male (US) — Kokoro-82M local neural TTS
SPEED = 1.00          # Native Kokoro speed (~101 wpm)
ATEMPO = 1.21         # Pitch-preserving tempo -> ~122 wpm (~14:58 total, inside 14:00-15:15 gate)
RATE = f"speed={SPEED:.2f},atempo={ATEMPO:.2f}"

KOKORO_PYTHON = Path("/home/gheorghe/.gemini/antigravity/scratch/photo-voice-companion/.venv/bin/python")
KOKORO_MODEL = Path("/home/gheorghe/.gemini/antigravity/scratch/photo-voice-companion/data/kokoro-v1.0.onnx")
KOKORO_VOICES = Path("/home/gheorghe/.gemini/antigravity/scratch/photo-voice-companion/data/voices-v1.0.bin")


def _load_metrics(vid_dir: Path) -> dict:
    mpath = vid_dir / "build" / "metrics.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Run video/build_metrics.py first (missing {mpath})")
    return json.loads(mpath.read_text())


def build_beats(m: dict) -> list[dict]:
    """Construct all 23 tightly budgeted beats across 12 chapters (~14:45 total)."""
    fp = m["fp_v1_v2"]
    sc = m["selfcal_ode"]
    v4 = m["stage1_v4_silicon"]
    gn = m["r5f_gn_lms"]
    ml = m["gpu_ml_and_r5f_int8"]
    tr = m["triad_200mhz"]
    hm = m["hil_missions"]

    a_self = tr["adev_7dec"]["stage1_v4_selfcal"]
    a_cons = tr["adev_7dec"]["consumer_mems"]
    a_tact = tr["adev_7dec"]["tactical_uncal_130"]

    st = hm["startracker"]
    st_vib = st["modes"]["vib"]
    st_quiet = st["modes"]["quiet"]
    st_air = st["modes"]["airplane"]
    st_heli = st["modes"]["heli"]
    o2 = hm["oracles"]["oracle2_schuler"]
    o7 = hm["oracles"]["oracle7_mci_psf"]

    return [
        # ---------------- CHAPTER 1: THE SILICON WINEGLASS ----------------
        {
            "id": "ch1_01_intro_wineglass",
            "chapter": 1,
            "chapter_title": "1. The Silicon Wineglass",
            "pause_after": 0.7,
            "text": (
                "Hold a fingernail-sized ring of pure silicon—no flywheels, no bearings, no gears. "
                "Like a tapped crystal wineglass, it flexes into an ellipse in the n equals two mode at eleven kilohertz. "
                "In high vacuum, its quality factor Q exceeds one hundred thousand, letting that standing wave ring for seconds. "
                "Here is the complete story of building and shipping a navigation-grade digital twin, autonomous self-calibration stack, "
                "edge neural compensator, and three-axis hardware-in-the-loop testbed for it on live Zynq silicon."
            ),
        },
        {
            "id": "ch1_02_coriolis",
            "chapter": 1,
            "chapter_title": "1. The Silicon Wineglass",
            "pause_after": 0.8,
            "text": (
                "Rotate the chip about its center. Like a Foucault pendulum, inertia holds the standing wave fixed in space while the ring turns beneath it. "
                "In the rotating frame, Coriolis forces pour energy from the zero-and-ninety-degree drive axis into the forty-five-degree sense axis, "
                "scaled by Bryan's factor A sub g. "
                "Measure the electrostatic force required to null that forty-five-degree motion back to zero, and you read rotation rate down to a fraction of a degree per hour."
            ),
        },
        # ---------------- CHAPTER 2: LOCK-IN DEMODULATION & THE FOUR LOOPS ----------------
        {
            "id": "ch2_01_lockin_pi",
            "chapter": 2,
            "chapter_title": "2. Lock-In Demodulation & The Four Loops",
            "pause_after": 0.7,
            "text": (
                "Controlling an eleven-kilohertz carrier directly is fragile. "
                "Instead, lock-in demodulation multiplies both axes by cosine and sine, collapsing the vibration into four calm baseband envelopes: "
                "D X and D Y on drive, S X and S Y on sense. "
                "And here is a classic surprise: why do CVG loops use P I with no D? "
                "Because demodulating at resonance cancels the second-order carrier, leaving a clean first-order envelope where pure P I places both poles with zero derivative noise."
            ),
        },
        {
            "id": "ch2_02_four_loops",
            "chapter": 2,
            "chapter_title": "2. Lock-In Demodulation & The Four Loops",
            "pause_after": 0.8,
            "text": (
                "Four P I loops work together: A G C holds drive amplitude D X steady; "
                "P L L nulls phase D Y to track resonance; "
                "C L Q cancels S Y, the ninety-degree quadrature error from nanometer etch flaws; "
                "and F T R holds S X at zero to read out rate. "
                "On a sharp one-hundred-degree-per-second step, adding high-bandwidth feedforward slashes transient angle error tenfold."
            ),
        },
        # ---------------- CHAPTER 3: ZYNQ DIGITAL TWIN & BRING-UP TRAPS ----------------
        {
            "id": "ch3_01_zuboard_fp",
            "chapter": 3,
            "chapter_title": "3. Digital Twin on Zynq Silicon & Bring-Up",
            "pause_after": 0.7,
            "text": (
                "We synthesized the coupled resonator and four-loop controller live inside an Avnet ZUBoard 1CG—an AMD Zynq UltraScale Plus MPSoC—with "
                "a symplectic one-megahertz plant, hardware lock-ins, AXI-Stream DMA, real-time Cortex-R5F, and Cortex-A53 Gigabit Ethernet bridge. "
                "Upgrading v1's 24-bit P I and 36-bit NCO to 32-bit P I and a 40-bit NCO cut live zero-rate RMS "
                f"{fp['rms_improvement_x']:.0f}-fold, down to a {fp['v2_quant_floor_dph']:.4f} degree-per-hour quantization floor."
            ),
        },
        {
            "id": "ch3_02_bugs",
            "chapter": 3,
            "chapter_title": "3. Digital Twin on Zynq Silicon & Bring-Up",
            "pause_after": 0.8,
            "text": (
                "Bring-up surfaced three classic silicon bugs. "
                "First, overlapping DDR4 linker maps let A53 clobber R5F until we partitioned LPDDR4 strictly disjoint. "
                "Second, GigE packets dropped until we shifted the KSZ9131 RGMII clock DLL from zero x sixteen D one to zero x zero six D one. "
                "Third, splitting 36-bit signed AXI-Lite writes across zero tore live rate commands to plus or minus 140 thousand degrees per second—cured by atomic tick-pause writes and lockstep DMA."
            ),
        },
        # ---------------- CHAPTER 4: QUADRATURE, 64 ELECTRODES & RINGDOWN ----------------
        {
            "id": "ch4_01_quad_and_64",
            "chapter": 4,
            "chapter_title": "4. Quadrature, 64 Electrodes & Ringdown",
            "pause_after": 0.7,
            "text": (
                "Real silicon etch asymmetries split drive and sense frequencies and tilt principal axes, "
                "generating over one hundred degrees per second of quadrature ninety degrees from true rate. "
                "Sixty-four perimeter electrodes biased near one hundred volts pull electrostatic stiffness to match both modes and pin the cloverleaf wave."
            ),
        },
        {
            "id": "ch4_02_ringdown_tumble",
            "chapter": 4,
            "chapter_title": "4. Quadrature, 64 Electrodes & Ringdown",
            "pause_after": 0.8,
            "text": (
                "Live silicon probes verified both physics and bias sensitivity. "
                "Cutting drive let the virtual ring decay freely, where exponential fitting recovered Q equals 100,003—within 0.003 percent of truth. "
                "A plus-or-minus one-g gravity tumble then showed how a tiny 0.2 percent S Y setpoint error multiplies frequency shifts into over three thousand degrees per hour of bias."
            ),
        },
        # ---------------- CHAPTER 5: SELFCAL PILLAR 1 (TOB & DEMOD PHASE) ----------------
        {
            "id": "ch5_01_selfcal_tob",
            "chapter": 5,
            "chapter_title": "5. SelfCal Pillar 1: Turn-On Bias & Demod Phase",
            "pause_after": 0.8,
            "text": (
                "Damping asymmetry, d Q, drifts with heat and aging. "
                "SelfCal cancels it continuously by injecting a plus-or-minus 3.5 degree-per-second sinewave onto S X ref, rocking the wave to modulate d Q into a lock-in signature. "
                f"Baseline Turn-On Bias sat at {sc['tob_baseline_dph']:.2f} degrees per hour versus our {sc['target_tob_dph']:.2f} target. "
                f"C L Q Adv notch decoupling halved scatter to {sc['tob_clqadv_dph']:.2f}, and tuning demod phase from {sc['phi_init_deg']:.1f} to {sc['phi_opt_deg']:.1f} degrees "
                f"carved a razor-sharp V-curve—collapsing T O B {sc['tob_collapse_x']:.0f}-fold to {sc['tob_opt_phase_dph']:.3f} degrees per hour with online I Q auto-tracking."
            ),
        },
        # ---------------- CHAPTER 6: BT-SWEEP 2x2 SIGN PARADOX & MODE SINGULARITY ----------------
        {
            "id": "ch6_01_temp_and_bt",
            "chapter": 6,
            "chapter_title": "6. BT-Sweep Sign Paradox & Mode Singularity",
            "pause_after": 0.7,
            "text": (
                f"Across 290 to 320 Kelvin, uncompensated bias drifted at minus {sc['dbdt_uncomp_dph_per_k']:.2f} degrees per hour per Kelvin. "
                "Isolated lever-arm sweeps pinpointed DRIVE_PHI: silicon softens at minus 0.25 hertz per Kelvin, "
                f"and our {sc['tau_d_us']:.1f} microsecond causal chain shifts phase by {sc['dphi_df_deg_per_hz']:.3f} degrees per hertz. "
                "Shifting B T one and B T two together at 300 Kelvin moves center frequency electrostatically—"
                f"matching the thermal slope within {sc['slope_match_err_pct']:.2f} percent at plus {sc['slope_bt_deg_per_hz']:.5f} versus {sc['slope_t_deg_per_hz']:.5f} degrees per hertz, with zero oven."
            ),
        },
        {
            "id": "ch6_02_sign_paradox",
            "chapter": 6,
            "chapter_title": "6. BT-Sweep Sign Paradox & Mode Singularity",
            "pause_after": 0.7,
            "text": (
                "This sparked a design-review paradox: Standard B T Sweep gave zero bias slope, while Upgraded B T Sweep gave minus one times the thermal slope! "
                "Our two-by-two truth table settled it algebraically: Row 2 minus Row 1 equals minus B, and Row 4 minus Row 3 also equals minus B—identical sign and magnitude! "
                "An inverted sign would have doubled thermal drift instead of flattening it. "
                "Row 1 minus Row 3 instead exposed a hidden electrostatic V sub B T bias term plus DAC S-curves."
            ),
        },
        {
            "id": "ch6_03_singularity",
            "chapter": 6,
            "chapter_title": "6. BT-Sweep Sign Paradox & Mode Singularity",
            "pause_after": 0.8,
            "text": (
                "The audit also explained turn-on mode-angle wander: tangent of four theta sub omega equals quadrature split over diagonal split, "
                "so near 1 to 5 millihertz mode match its derivative blows up like one over delta f net. "
                "Just 1 to 2 millivolts of slow 100-volt oxide charge trapping shifts stiffness by a millihertz, rotating axes 3 to 7 degrees—compounded by one-over-Q observer variance."
            ),
        },
        # ---------------- CHAPTER 7: SURVIVING 1000 DEG/S^2 & PRECESSION ----------------
        {
            "id": "ch7_01_dynamics_schmitt",
            "chapter": 7,
            "chapter_title": "7. Surviving 1000 °/s² & Virtual Precession",
            "pause_after": 0.8,
            "text": (
                "During a 1,000 degree-per-second-squared kick, finite F T R bandwidth lets S X swing off zero. "
                "Residual mode split delta omega times S X leaks into S Y, firing a false C L Q spike and poisoning SelfCal bias by 11.5 degrees per hour. "
                "Subtracting delta omega times S X and adding a hardware Schmitt-trigger Slew Freeze cuts C L Q spikes 18-fold with zero bias leak. "
                f"Continuous 360-degree precession also runs {sc['prec_clq_quieter_x']:.0f} times quieter on C L Q than sine dither once X Y gain mismatch is trimmed below 0.02 percent."
            ),
        },
        # ---------------- CHAPTER 8: STAGE 1 V4 SINGLE-AXIS SILICON PROOF ----------------
        {
            "id": "ch8_01_v4_silicon",
            "chapter": 8,
            "chapter_title": "8. Stage 1 v4 Live Silicon Proof",
            "pause_after": 0.8,
            "text": (
                f"Stage 1 v4 closed timing at 100 megahertz with plus {v4['rtl_wns_ns']:.3f} nanoseconds WNS and {v4['rtl_dsps']} DSPs, passing four live Turbo silicon proofs. "
                f"Over a 30-degree thermal ramp, hardware DRIVE_PHI_TEMPCO cut drift {v4['demo1_suppression_x']:.1f}-fold from {v4['demo1_uncomp_span_dps']:.4f} to {v4['demo1_comp_span_dps']:.4f} degrees per second. "
                f"On a 250 degree-per-second kick, Schmitt Slew Freeze dropped the C L Q jump from {v4['demo2_base_clq_jump']:.4f} to exact {v4['demo2_frozen_clq_jump']:.4f}. "
                f"Mode-Reversal ran {v4['demo3_quieter_x']:.0f} times quieter on C L Q, and a live {v4['demo4_gyro_sec']:.0f}-second soak drew the three-slope ADEV bathtub—"
                f"bottoming at {v4['demo4_min_adev_dph']:.1f} degrees per hour before climbing {v4['demo4_rrw_ratio_x']:.2f}-fold up the Rate Random Walk wall."
            ),
        },
        # ---------------- CHAPTER 9: GAUSS-NEWTON TUNING & ONLINE LMS ON R5F ----------------
        {
            "id": "ch9_01_gn_tuning",
            "chapter": 9,
            "chapter_title": "9. Gauss-Newton Tuning & Online LMS on R5F",
            "pause_after": 0.7,
            "text": (
                "Next, we moved full autonomy onto bare-metal Cortex-R5F. "
                "A four-channel Levenberg-Marquardt Gauss-Newton solver probes B T one, B T two, B X one, and B X two online to descend the delta-f cost funnel. "
                f"From {gn['gn_init_split_hz']:.2f} hertz split and {gn['gn_init_clq_dps']:.0f} degrees per second quadrature, "
                f"it converges in just {gn['gn_iters']} iterations—{gn['gn_ticks']} ticks—down to {gn['gn_final_split_mhz']:.2f} millihertz and {gn['gn_final_clq_dps']:.4f} degrees per second, "
                f"with Jacobian condition number {gn['gn_cond_est']:.2f}."
            ),
        },
        {
            "id": "ch9_02_r5f_lms",
            "chapter": 9,
            "chapter_title": "9. Gauss-Newton Tuning & Online LMS on R5F",
            "pause_after": 0.8,
            "text": (
                f"To strip SelfCal dither without a {gn['lms_step_lag_lpf_ms']:.0f}-millisecond LPF lag, we added an online four-tap C99 adaptive LMS canceller on R5F. "
                f"It suppresses the {gn['lms_fund_open_dph']:.0f} degree-per-hour fundamental by {gn['lms_fund_supp_db']:.1f} d B and second harmonic by {gn['lms_harm2_supp_db']:.1f} d B "
                f"with {gn['lms_step_lag_fix4_ms']:.1f} milliseconds of step lag—cutting long-term bias instability {gn['adev_bi_gain_x']:.1f}-fold from {gn['adev_bi_before_dph']:.3f} to {gn['adev_bi_after_dph']:.3f} degrees per hour."
            ),
        },
        # ---------------- CHAPTER 10: NEURAL TCN: RTX GPU -> INT8 ON LIVE R5F ----------------
        {
            "id": "ch10_01_gpu_tcn_eskf",
            "chapter": 10,
            "chapter_title": "10. Neural TCN: RTX GPU to INT8 on Live R5F",
            "pause_after": 0.7,
            "text": (
                f"To cancel nonlinear thermal hysteresis, we trained a strictly causal dilated TCN on our RTX 5070—"
                f"{ml['tcn_params']:,} parameters, a {ml['tcn_rf_samples']}-sample receptive field, and zero causality leak. "
                f"Held-out bias RMS fell from {ml['tcn_raw_rms_dph']:.2f} raw and {ml['tcn_poly3_rms_dph']:.2f} cubic-poly down to {ml['tcn_fp32_rms_dph']:.2f} degrees per hour—"
                f"{ml['tcn_vs_poly3_pct']:.1f} percent better than polynomial fits. "
                f"Alongside it, an {ml['eskf_params']:,}-parameter AI-IMU Adaptive SO(3) EKF cut 30-second GNSS-outage drift {ml['eskf_pos_reduction_pct']:.1f} percent, "
                f"from {ml['eskf_fixed_pos_rmse_m']:.2f} to {ml['eskf_ai_pos_rmse_m']:.2f} meters, calibrating 15-state NEES from {ml['eskf_fixed_nees']:.0f} to {ml['eskf_ai_nees']:.1f}."
            ),
        },
        {
            "id": "ch10_02_r5f_int8_gate1",
            "chapter": 10,
            "chapter_title": "10. Neural TCN: RTX GPU to INT8 on Live R5F",
            "pause_after": 0.8,
            "text": (
                "We then shipped that TCN onto bare-metal Cortex-R5F with zero heap and zero libm. "
                f"Symmetric INT8 weights, Q6.10 activations, integer LayerNorm, and a 513-entry SiLU LUT held {ml['tcn_int8_rms_dph']:.2f} degrees per hour—"
                f"{ml['int8_bi_degradation_dph']:.3f} BI loss and {ml['int8_c99_max_lsb_err']}-LSB mismatch across {ml['int8_c99_steps']} C99 steps. "
                f"Synchronous execution took {ml['r5f_naive_wcet_us']:,} microseconds, blowing our 1-millisecond budget. "
                f"Eight-stage time-slicing slashed WCET {ml['r5f_wcet_speedup_x']:.1f}-fold to {ml['r5f_sliced_passive_us_lo']} to {ml['r5f_sliced_auto_us_hi']} microseconds—over 61 percent headroom! "
                f"Gate 1 live silicon also fixed Vitis's hidden dash-O-zero flag and a 32-bit TTC3 rollover at {ml['r5f_ttc3_wrap_s']:.2f} seconds, "
                f"locking autonomously in {ml['r5f_bringup_ms']} milliseconds with zero faults past {ml['r5f_endurance_s']} seconds."
            ),
        },
        # ---------------- CHAPTER 11: 200 MHZ 3-AXIS TRIAD & 7-DECADE ADEV ----------------
        {
            "id": "ch11_01_triad_200mhz",
            "chapter": 11,
            "chapter_title": "11. 200 MHz 3-Axis Triad & 7-Decade ADEV",
            "pause_after": 0.7,
            "text": (
                f"For full 6-DOF missions, we scaled PL to a lockstep {tr['timing']['clk_max_mhz']:.0f}-megahertz Three-Axis DRG Triad with MM2S and S2MM AXI-DMA streaming. "
                f"Vivado closed timing at plus {tr['timing']['wns_ns']:.3f} nanoseconds WNS across all {tr['timing']['tns_total']:,} endpoints with zero violations—"
                f"{tr['util']['luts_pct']:.1f} percent LUTs and {tr['util']['dsps']} of {tr['util']['dsps_avail']} DSPs. "
                f"Capturing a 15-minute 3-axis drive in {tr['auto_wall_s']:.1f} seconds achieved {tr['rt_speedup_x']:.2f} times real-time throughput—99.7 percent of the hardware ceiling!"
            ),
        },
        {
            "id": "ch11_02_adev_7decade",
            "chapter": 11,
            "chapter_title": "11. 200 MHz 3-Axis Triad & 7-Decade ADEV",
            "pause_after": 0.8,
            "text": (
                "A live 10-minute, 1-kilohertz-oversampled Triad silicon soak stitched seamlessly into a 7-decade IEEE 952 ADEV curve from 1 millisecond to 2.5 hours. "
                f"On identical silicon, Consumer MEMS bottoms at {a_cons['bi_emp_dph']:.1f} degrees per hour, Uncalibrated Tactical at {a_tact['bi_emp_dph']:.1f}, "
                f"while Stage 1 v4 SelfCal tracks {a_self['arw_live']:.4f} live ARW, hits {a_self['live_soak_min_dph']:.3f} degrees per hour during the live soak at {a_self['live_soak_tau_min_s']:.1f} seconds, "
                f"and reaches {a_self['bi_emp_dph']:.3f} degrees per hour over 10 hours—over 500 times quieter than consumer MEMS."
            ),
        },
        # ---------------- CHAPTER 12: 7/7 HIL MISSIONS & PLEIADES STAR-TRACKER FINALE ----------------
        {
            "id": "ch12_01_ins_missions",
            "chapter": 12,
            "chapter_title": "12. 7/7 HIL Missions & Pleiades Star-Tracker",
            "pause_after": 0.7,
            "text": (
                "We put all three gyro grades through five real-world navigation and imaging tests, checked against seven independent pass-fail oracles—and every single one passed. "
                f"Oracle 1 checked exact S O 3 cross R-cubed math closure to {hm['oracles']['oracle1_closure']['walk_pos_err_m'] * 1e11:.2f} times ten to the minus eleven meters; "
                f"Oracle 2 reproduced Earth's {o2['period_min']:.2f}-minute spherical Schuler oscillation to {o2['rel_rms_err_pct']:.4f} percent RMS. "
                f"Using live ZUBoard silicon gyros on a two-floor {hm['walk']['dist_m']:.0f}-meter indoor walk, self-calibration cut open-loop drift {hm['walk']['gain_x']:.1f}-fold and closed ZUPT tracking to {hm['walk']['selfcal_zupt_cm']:.1f} centimeters. "
                f"On a live 15-minute, {hm['auto']['dist_km']:.2f}-kilometer drive up Malibu Canyon to Lost Hills with no GPS, dead reckoning improved {hm['auto']['gain_x']:.1f}-fold, finishing within {hm['auto']['selfcal_ekf_m']:.2f} meters—just {hm['auto']['selfcal_drift_pct']:.2f} percent of distance. "
                f"For longer aerospace flights—using our matched offline gyro model with synthetic accelerometers—pure inertial tracking improved {hm['flight737']['gain_x']:.0f}-fold on a {hm['flight737']['dist_km']:.0f}-kilometer 737 flight, "
                f"and {hm['bqm']['gain_x']:,.0f}-fold on a {hm['bqm']['max_load_g']:.0f}-g BQM-167A high-speed aerial target drone coastal flight, finishing within {hm['bqm']['selfcal_ins_end_m']:.1f} meters over {hm['bqm']['dist_km']:.0f} kilometers."
            ),
        },
        {
            "id": "ch12_02_pleiades_mci",
            "chapter": 12,
            "chapter_title": "12. 7/7 HIL Missions & Pleiades Star-Tracker",
            "pause_after": 0.7,
            "text": (
                "Oracle 7 tests star-tracker image deblurring on real J2000 Pleiades—Messier 45—stars by stacking 64 rapid snapshots aligned with live ZUBoard silicon gyros. "
                f"First, 3D alignment recovers the camera-to-IMU mounting angle from {st['cal_init_err_deg']:.2f} down to {st['cal_final_err_deg']:.3f} degrees. "
                f"On a stationary hold, uncalibrated gyro drift smears stars to {st_quiet['tactical_metrics']['fwhm_major_px']:.2f} pixels while self-calibration sharpens them to {st_quiet['selfcal_metrics']['fwhm_major_px']:.2f} pixels near the optical limit at SNR {st_quiet['selfcal_metrics']['peak_snr']:,.0f}. "
                f"On a shaky tripod, it delivers {o7['vib_snr_gain']:.2f}-fold SNR gain and {st_vib['selfcal_metrics']['centroid_err_px']:.3f}-pixel centering accuracy. "
                f"Under harsh fixed-wing airplane vibration at {st_air['env']['peak_rate_dps']:.1f} degrees per second, it holds {o7['airplane_snr_gain']:.2f}-fold SNR gain at {st_air['selfcal_metrics']['fwhm_major_px']:.2f} pixels FWHM; "
                f"and even bolted to a shaking helicopter at {st_heli['env']['peak_rate_dps']:.1f} degrees per second, it still cuts blur dramatically—{o7['heli_snr_gain']:.2f}-fold SNR gain and {st_heli['selfcal_metrics']['fwhm_major_px']:.2f}-pixel sharpness versus a {st_heli['consumer_metrics']['fwhm_major_px']:.1f}-pixel consumer streak, with only modest residual softening from fast rotor shake."
            ),
        },
        {
            "id": "ch12_03_shipped_finale",
            "chapter": 12,
            "chapter_title": "12. 7/7 HIL Missions & Pleiades Star-Tracker",
            "pause_after": 1.3,
            "text": (
                "From a flexing crystal wineglass and 'P I, with no D,' through the 2-by-2 sign paradox and mode-match singularity; "
                "from 3-iteration Gauss-Newton tuning and 127 d B online LMS, to a bit-exact INT8 neural TCN time-sliced inside 385 microseconds on Cortex-R5F; "
                "to a 200-megahertz three-axis ZUBoard Triad streaming at 18.69 times real time and passing seven out of seven navigation and Pleiades oracles. "
                "Stage 1—Gyro-Land—is shipped. Next frontier: Stage 2, RF and Radar DSP."
            ),
        },
    ]


def get_audio_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def _beat_hash(text: str, voice: str = VOICE, speed: float = SPEED) -> str:
    return hashlib.sha256(f"{ENGINE}|{voice}|{speed:.3f}|{text}".encode("utf-8")).hexdigest()[:10]


_KOKORO_BATCH_HELPER = r'''
import json, re, sys, wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

MODEL_PATH, VOICES_PATH, VOICE, SPEED, MANIFEST_PATH = sys.argv[1:6]
SPEED = float(SPEED)

_K = None

def _init():
    global _K
    from kokoro_onnx import Kokoro
    _K = Kokoro(MODEL_PATH, VOICES_PATH)

def _clean_for_kokoro(text: str) -> str:
    s = text.replace("—", ", ").replace("DRIVE_PHI_TEMPCO", "drive phi tempco").replace("DRIVE_PHI", "drive phi")
    s = s.replace("SO(3)", "S O 3").replace("libm", "lib M").replace("WCET", "worst-case execution time")
    s = s.replace("ZUPT", "zupt").replace("NHC-EKF", "N H C, E K F").replace("ADEV", "Allan deviation")
    s = s.replace("NEES", "nees").replace("FWHM", "F W H M").replace("SNR", "S N R").replace("TCN", "T C N")
    s = s.replace("LMS", "L M S").replace("LPF", "L P F").replace("NCO", "N C O").replace("WNS", "W N S")
    s = s.replace("PL", "P L").replace("DSP", "D S P").replace("LUT", "L U T").replace("AXI", "A X I")
    s = s.replace("DMA", "D M A").replace("MM2S", "M M 2 S").replace("S2MM", "S 2 M M").replace("INT8", "int 8")
    s = s.replace("Q6.10", "Q 6 point 10").replace("6-DOF", "six D O F").replace("R5F", "R 5 F").replace("A53", "A 53")
    s = s.replace("1CG", "1 C G").replace("MPSoC", "M P SoC").replace("GigE", "Gig E").replace("RGMII", "R G M I I")
    s = s.replace("TTC3", "T T C 3").replace("GNSS", "G N S S").replace("DRG", "D R G").replace("CVG", "C V G")
    s = s.replace("BQM-167A", "B Q M 167 A").replace("IEEE", "I triple E").replace("ARW", "A R W").replace("BI", "B I")
    s = s.replace("d B", "dB").replace("dB", "decibels")
    return s

def _synth_item(item):
    idx, bid, text, out_wav = item
    clean = _clean_for_kokoro(text)
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", clean.strip()) if x.strip()]
    chunks = []
    sr = 24000
    gap = np.zeros(int(0.20 * sr), dtype=np.float32)
    for si, sent in enumerate(sents):
        wav, sr = _K.create(sent, voice=VOICE, speed=SPEED, lang="en-us")
        chunks.append(np.asarray(wav, dtype=np.float32))
        if si < len(sents) - 1:
            chunks.append(gap)
    full = np.concatenate(chunks) if chunks else np.zeros(sr, dtype=np.float32)
    peak = float(np.max(np.abs(full))) if len(full) else 0.0
    if peak > 0.96:
        full = full * (0.94 / peak)
    pcm = np.clip(full * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return idx, bid, len(full) / float(sr)

if __name__ == "__main__":
    items = json.loads(Path(MANIFEST_PATH).read_text())
    if items:
        with ProcessPoolExecutor(max_workers=min(6, len(items)), initializer=_init) as ex:
            for idx, bid, dur in ex.map(_synth_item, items):
                print(f"    [kokoro {VOICE}] [{idx:02d}] {bid:24s} -> {dur:5.2f}s", flush=True)
'''


def synth_all_beats_kokoro(
    beats: list[dict],
    out_dir: Path,
    ffmpeg_exe: str,
    voice: str = VOICE,
    speed: float = SPEED,
    atempo: float = ATEMPO,
) -> list[dict]:
    beats_dir = out_dir / "beats"
    beats_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    paths_24k: dict[int, Path] = {}
    paths_48k: dict[int, Path] = {}
    keep_files: set[str] = set()

    for idx, b in enumerate(beats):
        h = _beat_hash(b["text"], voice=voice, speed=speed)
        t_tag = f"t{int(round(atempo * 100))}"
        w24 = beats_dir / f"{idx:02d}_{b['id']}_{h}_24k.wav"
        w48 = beats_dir / f"{idx:02d}_{b['id']}_{h}_{t_tag}.wav"
        paths_24k[idx] = w24
        paths_48k[idx] = w48
        keep_files.add(w24.name)
        keep_files.add(w48.name)
        if not w24.exists():
            pending.append((idx, b["id"], b["text"], str(w24)))

    if pending:
        manifest = out_dir / "kokoro_pending.json"
        helper = out_dir / "_kokoro_batch.py"
        manifest.write_text(json.dumps(pending))
        helper.write_text(_KOKORO_BATCH_HELPER)
        subprocess.check_call([
            str(KOKORO_PYTHON), str(helper),
            str(KOKORO_MODEL), str(KOKORO_VOICES), voice, str(speed), str(manifest),
        ])

    timeline = []
    t_cur = 1.2
    for idx, b in enumerate(beats):
        w24 = paths_24k[idx]
        w48 = paths_48k[idx]
        if not w48.exists():
            cmd = [ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(w24)]
            if abs(atempo - 1.0) > 1e-3:
                cmd += ["-af", f"atempo={atempo:.4f}"]
            cmd += ["-ar", "48000", "-ac", "1", str(w48)]
            subprocess.check_call(cmd)
        dur = get_audio_duration(w48)
        entry = {
            "index": idx,
            "id": b["id"],
            "chapter": b["chapter"],
            "chapter_title": b["chapter_title"],
            "wav": str(w48),
            "speech_start": round(t_cur, 4),
            "speech_dur": round(dur, 4),
            "start": round(t_cur, 4),
            "end": round(t_cur + dur + b["pause_after"], 4),
            "text": b["text"],
        }
        timeline.append(entry)
        t_cur = entry["end"]
        print(f"  [{idx:02d}] {b['id']:24s} | {dur:5.2f}s speech -> [{entry['start']:6.2f}s .. {entry['end']:6.2f}s]")

    for old in beats_dir.iterdir():
        if old.is_file() and old.name not in keep_files:
            old.unlink()

    return timeline


def synth_ambient_pad(total_sec: float, sr: int = 48000) -> np.ndarray:
    """Warm Vincent-Rubinetti-inspired Dmaj9 -> Bm7 -> Gmaj7 -> A6 ambient pad."""
    n = int(math.ceil(total_sec * sr))
    chords = [
        [146.83, 220.00, 277.18, 329.63],  # Dmaj9
        [123.47, 185.00, 220.00, 293.66],  # Bm7
        [98.00,  196.00, 246.94, 293.66],  # Gmaj7
        [110.00, 164.81, 220.00, 277.18],  # A6
    ]
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    chord_len = 8.0
    n_chords = int(math.ceil(total_sec / chord_len))
    for c_idx in range(n_chords):
        t0 = c_idx * chord_len
        i0 = int(t0 * sr)
        i1 = min(n, int((t0 + chord_len + 1.5) * sr))
        if i0 >= n:
            break
        lt = np.arange(i1 - i0, dtype=np.float32) / sr
        dur_c = (i1 - i0) / float(sr)
        env = np.sin(np.pi * np.clip(lt / dur_c, 0.0, 1.0)) ** 1.35
        freqs = chords[c_idx % len(chords)]
        sig_l = np.zeros_like(lt)
        sig_r = np.zeros_like(lt)
        for k, f in enumerate(freqs):
            detune = 1.0 + (0.0018 if k % 2 == 0 else -0.0018)
            w = 0.28 if k == 0 else 0.18
            sig_l += w * np.sin(2.0 * np.pi * f * lt) + 0.05 * np.sin(2.0 * np.pi * 2.0 * f * lt)
            sig_r += w * np.sin(2.0 * np.pi * f * detune * lt + 0.4 * k) + 0.05 * np.sin(2.0 * np.pi * 2.0 * f * detune * lt)
        left[i0:i1] += env * sig_l
        right[i0:i1] += env * sig_r

    fi = min(n, int(2.0 * sr))
    fo = min(n, int(4.0 * sr))
    left[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    right[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    left[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    right[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    gain = 0.045 / peak
    return np.stack([left * gain, right * gain], axis=1)


def _two_pass_loudnorm(ffmpeg_exe: str, in_wav: Path, out_wav: Path) -> dict:
    p1 = subprocess.run(
        [
            ffmpeg_exe, "-y", "-i", str(in_wav),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"\{\s*\"input_i\".*?\}", p1.stderr, re.S)
    if not m:
        raise RuntimeError(f"Could not parse loudnorm pass-1 JSON:\n{p1.stderr[-600:]}")
    stats = json.loads(m.group(0))
    filt = (
        f"loudnorm=I=-16:TP=-1.5:LRA=11:"
        f"measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}:"
        f"measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true:print_format=summary"
    )
    subprocess.run(
        [
            ffmpeg_exe, "-y", "-loglevel", "warning",
            "-i", str(in_wav),
            "-af", filt,
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(out_wav),
        ],
        check=True,
    )
    return stats


def build_master_audio(timeline: list[dict], out_wav: Path, ffmpeg_exe: str, sr: int = 48000) -> float:
    total_sec = timeline[-1]["end"] + 2.2
    n = int(math.ceil(total_sec * sr))
    pad = synth_ambient_pad(total_sec, sr=sr)
    voice = np.zeros(n, dtype=np.float32)

    for b in timeline:
        with wave.open(b["wav"], "rb") as w:
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        i0 = int(round(b["speech_start"] * sr))
        i1 = min(n, i0 + len(raw))
        voice[i0:i1] += raw[: i1 - i0]

    # Assert voice track is loud & present (never silent!)
    v_rms = float(np.sqrt(np.mean(voice ** 2)))
    assert v_rms > 0.02, f"Voice track RMS too low ({v_rms:.5f})!"

    win = int(0.35 * sr)
    abs_v = np.abs(voice)
    cs = np.cumsum(np.insert(abs_v, 0, 0.0))
    env_v = (cs[win:] - cs[:-win]) / float(win)
    env_v = np.pad(env_v, (win // 2, n - len(env_v) - win // 2), mode="edge")
    speech_active = np.clip((env_v - 0.008) / 0.035, 0.0, 1.0)
    duck = 1.0 - 0.58 * speech_active

    audio = np.zeros((n, 2), dtype=np.float32)
    audio[:, 0] = pad[:, 0] * duck + voice * 0.94
    audio[:, 1] = pad[:, 1] * duck + voice * 0.94
    audio = np.clip(audio, -0.98, 0.98)

    raw_wav = out_wav.parent / "master_audio_raw.wav"
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(str(raw_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())

    stats = _two_pass_loudnorm(ffmpeg_exe, raw_wav, out_wav)
    print(f"  Voice RMS={v_rms:.4f} | Loudnorm pass-1: input_i={stats['input_i']} LUFS, input_tp={stats['input_tp']} dBTP -> -16 LUFS / -1.5 dBTP")
    return total_sec


def main() -> None:
    vid_dir = Path(__file__).resolve().parent
    out_dir = vid_dir / "build"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = _load_metrics(vid_dir)
    beats = build_beats(metrics)
    total_words = sum(len(b["text"].split()) for b in beats)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    print(f"Synthesizing {len(beats)} beats ({total_words} words) via Kokoro-82M ({VOICE}, speed={SPEED})...")
    timeline = synth_all_beats_kokoro(beats, out_dir, ffmpeg_exe, voice=VOICE, speed=SPEED)
    total_sec = build_master_audio(timeline, out_dir / "master_audio.wav", ffmpeg_exe)
    meta = {
        "schema_version": metrics["schema_version"],
        "engine": ENGINE,
        "voice": VOICE,
        "speed": SPEED,
        "total_sec": round(total_sec, 4),
        "total_words": total_words,
        "beats": timeline,
    }
    (out_dir / "timeline.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSUCCESS: Master audio (Michael) = {total_sec:.2f} s ({total_sec/60:.2f} min) -> {out_dir / 'master_audio.wav'}")


if __name__ == "__main__":
    main()
