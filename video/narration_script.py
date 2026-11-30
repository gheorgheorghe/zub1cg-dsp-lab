#!/usr/bin/env python3
"""Generate synchronized 3Blue1Brown-style neural narration + subtle ambient pad
for the ~10-minute Gyro-Land summary video.

Outputs:
  video/build/beats/beat_XX.wav
  video/build/timeline.json   (exact start/end seconds for every beat & chapter)
  video/build/master_audio.wav (48 kHz stereo narration + -27 dB warm ambient pad)
"""

from __future__ import annotations
import asyncio
import json
import math
from pathlib import Path
import subprocess
import sys
import wave

import edge_tts
import imageio_ffmpeg
import numpy as np

VOICE = "en-US-AndrewNeural"  # Warm, calm, natural math-explainer cadence
RATE = "-4%"

# 27 tightly choreographed beats across 9 chapters (~10 minutes total!)
BEATS: list[dict] = [
    # ---------------- CHAPTER 1: THE SILICON WINEGLASS ----------------
    {
        "id": "ch1_01_intro",
        "chapter": 1,
        "chapter_title": "1. The Silicon Wineglass",
        "pause_after": 1.1,
        "text": (
            "Imagine holding a microscopic ring of pure silicon, smaller than your fingernail, "
            "with no spinning flywheels, no ball bearings, and no moving gears. "
            "Yet somehow, this silent chip can sense the rotation of the Earth itself, "
            "down to a small fraction of a degree per hour. "
            "How does it work? And what happens when you try to build a complete, "
            "navigation-grade digital twin and control system for it on a real FPGA?"
        ),
    },
    {
        "id": "ch1_02_wineglass",
        "chapter": 1,
        "chapter_title": "1. The Silicon Wineglass",
        "pause_after": 0.9,
        "text": (
            "The physics begins with an old parlor trick: tap the rim of a crystal wineglass. "
            "The rim flexes into an ellipse—stretching horizontally, then vertically—in what physicists "
            "call the n equals two flexural mode, oscillating at around eleven thousand times per second. "
            "Because the silicon ring is suspended in high vacuum, its quality factor Q exceeds one hundred thousand, "
            "meaning once excited, that standing wave wants to ring smoothly for seconds at a time."
        ),
    },
    {
        "id": "ch1_03_coriolis",
        "chapter": 1,
        "chapter_title": "1. The Silicon Wineglass",
        "pause_after": 1.2,
        "text": (
            "Now rotate the chip about its center. Just like a Foucault pendulum swinging in a rotating room, "
            "inertia tries to keep the standing wave fixed in space while the silicon ring turns underneath it. "
            "In the chip's rotating frame, the Coriolis force pours energy out of the primary drive axis "
            "at zero and ninety degrees, and into the orthogonal sense axis at forty-five degrees, "
            "scaled by Bryan's angular gain factor, A sub g. "
            "Measure how hard you have to push back to keep that forty-five degree motion at zero, "
            "and you have measured rotation rate."
        ),
    },
    # ---------------- CHAPTER 2: DEMODULATION & THE FOUR LOOPS ----------------
    {
        "id": "ch2_01_lockin",
        "chapter": 2,
        "chapter_title": "2. Lock-In Demodulation & The Four Loops",
        "pause_after": 0.9,
        "text": (
            "There is an immediate engineering catch. Everything inside the ring is vibrating at eleven kilohertz. "
            "Trying to run a feedback controller directly on an eleven kilohertz carrier is messy and fragile. "
            "So instead, we step into a rotating reference frame using a lock-in demodulator. "
            "Multiply both axes by the carrier's cosine and sine, low-pass filter, "
            "and that frantic eleven kilohertz vibration collapses into just four slow, intuitive baseband numbers: "
            "D X and D Y on the drive axis, and S X and S Y on the sense axis."
        ),
    },
    {
        "id": "ch2_02_pi_no_d",
        "chapter": 2,
        "chapter_title": "2. Lock-In Demodulation & The Four Loops",
        "pause_after": 0.9,
        "text": (
            "Here is one of the prettiest mathematical surprises in gyro control. "
            "The raw mechanical resonator is a sharp, second-order spring-mass system. "
            "You might assume you need a full P I D controller with a derivative term to damp it. "
            "Wait—why do real CVG controllers use P I, with no D? "
            "Because once you demodulate at the resonant frequency, the fast second-order carrier cancels out, "
            "and the slow baseband envelope obeys a clean first-order exponential lag! "
            "A pure P I loop already places both closed-loop poles with zero high-frequency noise amplification."
        ),
    },
    {
        "id": "ch2_03_four_loops",
        "chapter": 2,
        "chapter_title": "2. Lock-In Demodulation & The Four Loops",
        "pause_after": 1.2,
        "text": (
            "Four dedicated P I loops then work in harmony. "
            "A G C holds the drive amplitude D X rock-steady. "
            "The P L L drives phase error D Y to zero, locking onto the exact resonant frequency. "
            "C L Q—Closed-Loop Quadrature—nulls out S Y, the ninety-degree stiffness error caused by microscopic fabrication flaws. "
            "And F T R—Force-to-Rebalance—holds S X at zero. "
            "When we inject a sharp one hundred degree-per-second step, Coriolis kicks S X, "
            "F T R ramps smoothly to cancel it, and adding a high-bandwidth feedforward term slashes transient angle error tenfold."
        ),
    },
    # ---------------- CHAPTER 3: DIGITAL TWIN ON ZYNQ SILICON ----------------
    {
        "id": "ch3_01_zuboard",
        "chapter": 3,
        "chapter_title": "3. Building a Digital Twin on Zynq Silicon",
        "pause_after": 0.9,
        "text": (
            "Rather than leaving these equations in Python, we built the entire coupled resonator and four-loop controller "
            "live inside an Avnet ZUBoard 1CG—an AMD Zynq UltraScale Plus MPSoC. "
            "Inside the programmable logic, a custom symplectic two-degree-of-freedom MEMS plant ticks at one megahertz, "
            "coupled directly to hardware lock-in demodulators, four thirty-two-bit anti-windup P I engines, "
            "and an AXI-Stream DMA pipeline. "
            "A Cortex-R5F handles real-time orchestration while a Cortex-A53 streams live telemetry over Gigabit Ethernet."
        ),
    },
    {
        "id": "ch3_02_fixed_point",
        "chapter": 3,
        "chapter_title": "3. Building a Digital Twin on Zynq Silicon",
        "pause_after": 0.9,
        "text": (
            "Bringing this hardware to life taught us two unforgettable lessons in fixed-point arithmetic. "
            "Our first silicon build used twenty-four-bit P I outputs and a thirty-six-bit NCO, "
            "leaving a quantization step of roughly fifteen degrees per hour. "
            "Upgrading the P I controllers to thirty-two bits and widening the NCO to forty bits "
            "cut steady-state error by more than two hundred times—down to a pure quantization floor "
            "of zero point zero two seven degrees per hour, ten times quieter than the sensor's thermal noise."
        ),
    },
    {
        "id": "ch3_03_bugs",
        "chapter": 3,
        "chapter_title": "3. Building a Digital Twin on Zynq Silicon",
        "pause_after": 1.1,
        "text": (
            "Of course, real board bring-up never hands you a free victory. "
            "Early on, our A53 network bridge silently corrupted our R5F real-time core—traced to an overlapping DDR4 linker map. "
            "Then Gigabit Ethernet frames dropped dead until we inspected the KSZ9131 PHY's RGMII transmit-clock DLL register "
            "and shifted its skew pad from zero x sixteen D one to zero x zero six D one, snapping the eye wide open. "
            "With the digital twin rock solid, we could now attack the hardest physics problems in navigation-grade MEMS."
        ),
    },
    # ---------------- CHAPTER 4: REAL-WORLD ENEMIES ----------------
    {
        "id": "ch4_01_quad_and_64",
        "chapter": 4,
        "chapter_title": "4. Quadrature, 100V Electrostatics & Mode Pinning",
        "pause_after": 0.9,
        "text": (
            "In an ideal textbook ring, the drive and sense modes share the exact same resonant frequency. "
            "In real silicon, nanometer-scale etch asymmetries split those frequencies and tilt the principal axes, "
            "creating massive quadrature error—often more than one hundred degrees per second of false signal "
            "sitting just ninety degrees away from your true rotation rate. "
            "Around the perimeter, sixty-four electrostatic electrodes biased near one hundred volts "
            "pull the stiffness electrostatically to match the two modes and pin the standing wave onto its target angle."
        ),
    },
    {
        "id": "ch4_02_ringdown_tumble",
        "chapter": 4,
        "chapter_title": "4. Quadrature, 100V Electrostatics & Mode Pinning",
        "pause_after": 1.1,
        "text": (
            "To validate these effects on our ZUBoard hardware, we added a Turbo clock divider and built three live bench tests. "
            "First, shutting off the drive lets the ring decay freely, and our exponential ringdown fit "
            "recovered Q equals one hundred thousand and three—within zero point zero zero three percent of truth. "
            "Second, simulating a plus-or-minus one-g gravity tumble revealed how a tiny zero point two percent error "
            "in the quadrature setpoint S Y multiplies gravity-induced frequency shifts into more than three thousand degrees per hour of bias!"
        ),
    },
    # ---------------- CHAPTER 5: SELFCAL PILLAR 1 (TOB) ----------------
    {
        "id": "ch5_01_selfcal_idea",
        "chapter": 5,
        "chapter_title": "5. SelfCal Pillar 1: Turn-On Bias & Demod Phase",
        "pause_after": 0.9,
        "text": (
            "Even after mode-matching, one stubborn bias source remains: damping asymmetry, or d Q—slightly unequal energy loss "
            "along different angles of the ring. Because d Q drifts with temperature and aging, "
            "how do you cancel it continuously without stopping the gyroscope? "
            "The trick is SelfCal: add a gentle, low-frequency sinewave—just plus or minus three and a half degrees per second—on top of the F T R setpoint S X ref. "
            "That rocks the standing wave back and forth slightly, modulating d Q into a tiny lock-in signature you can measure and subtract in real time."
        ),
    },
    {
        "id": "ch5_02_tob_fixes",
        "chapter": 5,
        "chapter_title": "5. SelfCal Pillar 1: Turn-On Bias & Demod Phase",
        "pause_after": 1.1,
        "text": (
            "Look at what happens across consecutive power cycles—our Turn-On Bias, or T O B. "
            "At baseline, turn-on scatter sat at one point one two degrees per hour, far above the zero point one six target. "
            "Why? Two reasons. First, the standard C L Q loop tried to fight the intentional SelfCal dither; "
            "enabling C L Q Adv—which notch-decouples C L Q from the dither band—immediately cut scatter in half. "
            "Second, the dither demodulator phase was off by just two point nine degrees: one twenty-eight point two instead of one thirty-one point one! "
            "Sweeping that phase carved a razor-sharp V-curve, collapsing T O B thirty-nine-fold down to zero point zero two eight degrees per hour—and an online I Q observer keeps it locked automatically."
        ),
    },
    # ---------------- CHAPTER 6: SELFCAL PILLAR 2 (BT-SWEEP SIGN PARADOX) ----------------
    {
        "id": "ch6_01_temp_problem",
        "chapter": 6,
        "chapter_title": "6. SelfCal Pillar 2: The BT-Sweep Sign Paradox",
        "pause_after": 0.9,
        "text": (
            "Next came the hardest challenge: temperature stability from two hundred ninety to three hundred twenty Kelvin, "
            "without putting every single sensor into an expensive factory oven. "
            "Across thirty Kelvin, the uncompensated bias drifted by minus two point five six degrees per hour per Kelvin—an eighty-five degree-per-hour staircase! "
            "By running isolated single-parameter lever-arm tests—holding mode angles fixed so one-over-Q noise couldn't corrupt the sweep—we ruled out tuning voltages and frequency split, which were three hundred twenty times too small. "
            "The true culprit was DRIVE_PHI: the electrical phase alignment shifting linearly with resonant frequency."
        ),
    },
    {
        "id": "ch6_02_bt_proxy",
        "chapter": 6,
        "chapter_title": "6. SelfCal Pillar 2: The BT-Sweep Sign Paradox",
        "pause_after": 0.9,
        "text": (
            "Silicon's Young's modulus softens with heat at minus zero point two five hertz per Kelvin. "
            "And any causal analog and digital signal chain with a fifty-five microsecond group delay has a negative phase slope: "
            "minus zero point zero two zero degrees per hertz. "
            "To measure that slope at room temperature—with zero thermal chamber—we invented the Upgraded B T Sweep: "
            "shift both symmetric bias-tuning electrodes B T one and B T two together at three hundred Kelvin to move center frequency electrostatically, "
            "and retune DRIVE_PHI at each step. "
            "The room-temperature slope matched the real thermal sweep within two point five percent: plus zero point zero one nine seven versus plus zero point zero two zero three degrees per hertz!"
        ),
    },
    {
        "id": "ch6_03_sign_paradox",
        "chapter": 6,
        "chapter_title": "6. SelfCal Pillar 2: The BT-Sweep Sign Paradox",
        "pause_after": 1.2,
        "text": (
            "Wait—here is the paradox that sparked intense debate during design review. "
            "When you ran a Standard B T Sweep with DRIVE_PHI held fixed, the bias barely moved at all: zero slope! "
            "And when you retuned DRIVE_PHI during the Upgraded B T Sweep, the bias slope came out minus one times the thermal sweep! "
            "Did that mean the compensation had a sign error? Put all four experiments into a two-by-two table and let algebra speak. "
            "Row two minus row one is minus B. Row four minus row three is also minus B—identical sign and magnitude! "
            "If the sign had been wrong, thermal drift would have doubled to one hundred seventy degrees per hour instead of flattening below zero point zero five. "
            "What row one minus row three actually revealed was a hidden electrostatic V sub B T bias term inside the B T sweep, "
            "plus discrete tuning DAC steps producing the repeatable S-curve!"
        ),
    },
    # ---------------- CHAPTER 7: MYSTERY #2 (MODE-ANGLE SINGULARITY) ----------------
    {
        "id": "ch7_01_singularity",
        "chapter": 7,
        "chapter_title": "7. Mystery #2: The Mode-Match Singularity",
        "pause_after": 0.9,
        "text": (
            "That review also raised a second deep mystery: why does the measured mode angle seem to wander from one power cycle to the next? "
            "The answer hides inside a classic eigenvalue singularity. "
            "The mode angle theta sub omega satisfies tangent of four theta equals the off-diagonal quadrature split divided by the diagonal frequency split. "
            "When you tune a high-Q ring near perfect mode match—say, one to five millihertz of net split—the derivative blows up like one over delta f net!"
        ),
    },
    {
        "id": "ch7_02_culprits",
        "chapter": 7,
        "chapter_title": "7. Mystery #2: The Mode-Match Singularity",
        "pause_after": 1.1,
        "text": (
            "Near that singularity, a microscopic one millihertz perturbation rotates the principal axes by three to seven full degrees! "
            "Where does a one millihertz shift come from across turn-ons? "
            "At one hundred volts of bias, electrostatic sensitivity scales with twice the bias voltage, "
            "so just one to two millivolts of slow dielectric charge trapping across the isolation oxide shifts stiffness by several millihertz—growing logarithmically with power-off dwell time. "
            "Add to that the observer layer—fitting tiny one-over-Q damping anisotropy on an ultra-symmetric ring—and you explain both the physical drift and the calibration scatter in one unified picture."
        ),
    },
    # ---------------- CHAPTER 8: SELFCAL PILLAR 3 (1000 DEG/S^2 & PRECESSION) ----------------
    {
        "id": "ch8_01_dynamics_kick",
        "chapter": 8,
        "chapter_title": "8. SelfCal Pillar 3: Surviving 1000 °/s² & Precession",
        "pause_after": 0.9,
        "text": (
            "Our third frontier was raw dynamics: slamming the gyroscope with a one thousand degree-per-second-squared angular acceleration ramp—fifteen degrees per second in just fifteen milliseconds. "
            "During such a violent kick, finite F T R bandwidth lets S X swing briefly off zero. "
            "Residual mode split delta omega times S X rotates that kick straight into S Y, fooling the C L Q loop into firing a massive false quadrature spike. "
            "Worse still, with SelfCal turned on, that broadband transient leaks into the d Q integrator and poisons the gyro bias by eleven and a half degrees per hour!"
        ),
    },
    {
        "id": "ch8_02_schmitt_and_prec",
        "chapter": 8,
        "chapter_title": "8. SelfCal Pillar 3: Surviving 1000 °/s² & Precession",
        "pause_after": 1.2,
        "text": (
            "The fix comes straight from physical timescales: mechanical fabrication stiffness drifts over minutes with heat—never in fifteen milliseconds! "
            "So we subtract delta omega times S X directly at the C L Q summing node, and add a hardware Schmitt-trigger Slew Freeze "
            "that holds the C L Q integrator whenever S X crosses threshold, releasing only after two milliseconds of quiet recovery. "
            "C L Q spikes plummet eighteen-fold, SelfCal bias poisoning drops to zero, and rate-adaptive dither extends linear range past three hundred degrees per second. "
            "We also answered an open architectural question: replacing F T R-setpoint sine dither with continuous virtual precession—rotating the wave around three hundred sixty degrees—makes C L Q eight times quieter and immune to demod phase drift, provided you trim X Y electrode gain mismatch below zero point zero two percent."
        ),
    },
    # ---------------- CHAPTER 9: STAGE 1 V4 LIVE ON REAL SILICON ----------------
    {
        "id": "ch9_01_rtl_closure",
        "chapter": 9,
        "chapter_title": "9. Closing the Loop on Real Silicon (Stage 1 v4)",
        "pause_after": 0.9,
        "text": (
            "Finally, we synthesized all of these breakthroughs directly into our ZUBoard 1CG programmable logic as Stage 1 version four. "
            "By pipelining the two-stage DRIVE_PHI frequency rotation and the delta-omega-times-S-X decoupling multiply into dedicated DSP48E2 registers, "
            "Vivado closed timing with a clean plus one point five six nanoseconds of worst negative slack across forty thousand endpoints, "
            "using barely a quarter of the chip's DSPs."
        ),
    },
    {
        "id": "ch9_02_live_demos_1_3",
        "chapter": 9,
        "chapter_title": "9. Closing the Loop on Real Silicon (Stage 1 v4)",
        "pause_after": 0.9,
        "text": (
            "Booting the bitstream over JTAG and running four live hardware experiments at Turbo speed delivered decisive silicon proof. "
            "Across a thirty-degree thermal ramp, hardware DRIVE_PHI_TEMPCO crushed the uncompensated drift seventy-two-point-five-fold, "
            "from zero point four one three down to zero point zero zero five seven degrees per second. "
            "Under a violent two hundred fifty degree-per-second Coriolis kick, the hardware Schmitt-trigger Slew Freeze dropped the C L Q jump "
            "from zero point five two five down to an exact zero point zero zero zero zero. "
            "And hardware Mode Reversal ran fifty-nine times quieter on C L Q than F T R-setpoint sine dither while tracking fifty degrees per second to zero point zero three percent."
        ),
    },
    {
        "id": "ch9_03_adev_finale",
        "chapter": 9,
        "chapter_title": "9. Closing the Loop on Real Silicon (Stage 1 v4)",
        "pause_after": 1.6,
        "text": (
            "For our closing test, we enabled the on-chip four-lane thermal noise generator alongside a fifty-two-bit Rate Random Walk accumulator "
            "and ran a live one hundred twenty second Turbo Allan Deviation soak straight off the ZUBoard. "
            "There it was—drawn directly by real silicon: the classic three-slope Allan Deviation bathtub. "
            "Falling along minus one-half Angle Random Walk, bottoming out at the Bias Instability floor near one point five seconds, "
            "and climbing three-point-one times up the plus one-half Rate Random Walk right wall. "
            "From a flexing crystal wineglass, through a two-by-two algebraic sign paradox, to a live closed-loop silicon digital twin—that is Gyro-Land, closed out cleanly. "
            "Next stop: Stage 2, RF and Radar DSP."
        ),
    },
]


def get_audio_duration(ffmpeg_exe: str, path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


async def synth_all_beats(out_dir: Path, ffmpeg_exe: str) -> list[dict]:
    beats_dir = out_dir / "beats"
    beats_dir.mkdir(parents=True, exist_ok=True)
    timeline = []
    t_cur = 1.2  # 1.2 s clean opening title fade-in before voice begins

    for idx, b in enumerate(BEATS):
        mp3_path = beats_dir / f"{idx:02d}_{b['id']}.mp3"
        wav_path = beats_dir / f"{idx:02d}_{b['id']}.wav"
        if not mp3_path.exists():
            comm = edge_tts.Communicate(b["text"], VOICE, rate=RATE)
            await comm.save(str(mp3_path))
        if not wav_path.exists():
            subprocess.check_call(
                [ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(mp3_path), "-ar", "48000", "-ac", "1", str(wav_path)]
            )
        dur = get_audio_duration(ffmpeg_exe, wav_path)
        entry = {
            "index": idx,
            "id": b["id"],
            "chapter": b["chapter"],
            "chapter_title": b["chapter_title"],
            "wav": str(wav_path),
            "speech_start": round(t_cur, 4),
            "speech_dur": round(dur, 4),
            "start": round(t_cur, 4),
            "end": round(t_cur + dur + b["pause_after"], 4),
            "text": b["text"],
        }
        timeline.append(entry)
        t_cur = entry["end"]
        print(f"  [{idx:02d}] {b['id']:22s} | {dur:5.2f}s speech -> [{entry['start']:6.2f}s .. {entry['end']:6.2f}s]")

    return timeline


def synth_ambient_pad(total_sec: float, sr: int = 48000) -> np.ndarray:
    """Synthesize a calm, subtle Vincent-Rubinetti-inspired warm harmonic synth pad
    in D-major / B-minor pentatonic (gentle slow chord swells, zero harshness)."""
    n = int(math.ceil(total_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    # Warm 4-chord progression cycling every 32 seconds: Dmaj9 -> Bm7 -> Gmaj7 -> A6
    chords = [
        [146.83, 220.00, 277.18, 329.63],  # D3, A3, C#4, E4 (Dmaj9)
        [123.47, 185.00, 220.00, 293.66],  # B2, F#3, A3, D4 (Bm7)
        [98.00,  196.00, 246.94, 293.66],  # G2, G3, B3, D4 (Gmaj7)
        [110.00, 164.81, 220.00, 277.18],  # A2, E3, A3, C#4 (A6)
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
        # Smooth raised-cosine swell envelope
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

    # Subtle gentle fade-in (2 s) and fade-out (4 s)
    fi = min(n, int(2.0 * sr))
    fo = min(n, int(4.0 * sr))
    left[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    right[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    left[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    right[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    # Normalize pad very gently to -27 dBFS under narration
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    gain = 0.042 / peak
    return np.stack([left * gain, right * gain], axis=1)


def build_master_audio(timeline: list[dict], out_wav: Path, sr: int = 48000) -> float:
    total_sec = timeline[-1]["end"] + 2.5  # 2.5 s closing outro hold
    n = int(math.ceil(total_sec * sr))
    audio = synth_ambient_pad(total_sec, sr=sr)

    for b in timeline:
        with wave.open(b["wav"], "rb") as w:
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        i0 = int(round(b["speech_start"] * sr))
        i1 = min(n, i0 + len(raw))
        seg = raw[: i1 - i0] * 0.92
        audio[i0:i1, 0] += seg
        audio[i0:i1, 1] += seg

    audio = np.clip(audio, -0.98, 0.98)
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return total_sec


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "build"
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    print(f"Synthesizing {len(BEATS)} narrated beats via edge-tts ({VOICE}, rate={RATE})...")
    timeline = asyncio.run(synth_all_beats(out_dir, ffmpeg_exe))
    total_sec = build_master_audio(timeline, out_dir / "master_audio.wav")
    meta = {
        "voice": VOICE,
        "rate": RATE,
        "total_sec": round(total_sec, 4),
        "beats": timeline,
    }
    (out_dir / "timeline.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSUCCESS: Master audio = {total_sec:.2f} s ({total_sec/60:.2f} min) -> {out_dir / 'master_audio.wav'}")


if __name__ == "__main__":
    main()
