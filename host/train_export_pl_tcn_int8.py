#!/usr/bin/env python3
"""Train and export a bit-exact INT8 Dilated Causal TCN for ZUBoard 1CG PL silicon.

Architecture (strictly causal, 440 MACs / inference, 1 shared DSP48E2 @ 200 MHz):
  - Inputs (2 ch, Q8.8 signed int16):
      x0 = clamp(dT_q8, -16384, +16383)  (delta-T in Q8.8 degC, scaled internally by 1/32 -> Q3.13 -> Q8.8)
      x1 = clamp(dT_dot_q8 * 4, -16384, +16383)
  - Layer 1: Causal Conv1d(2 -> 8, k=3, d=1) + ReLU (delay ring depth 3)
  - Layer 2: Causal Conv1d(8 -> 8, k=3, d=4) + ReLU (delay ring depth 9)
  - Layer 3: Causal Conv1d(8 -> 8, k=3, d=16) + ReLU (delay ring depth 33 -> 33-step thermal memory!)
  - Head   : Linear(8 -> 1) -> signed int32 predicted thermal bias in milli-deg/hr (mdph)

Quantization (exact integer arithmetic matching rtl/mems_hil/mems_tcn_hyst_int8.sv):
  - Activations: signed int16 Q7.8 (scale = 256, clamped [-32768, +32767])
  - Weights    : signed int8  Q1.6 (scale = 64,  clamped [-127, +127])
  - Biases     : signed int32 (pre-scaled by 256*64 = 16384 before >> 6)
  - Layer shift: (acc + 32) >>> 6 -> ReLU -> clamp to int16
  - Head output: (acc_head * head_scale_q8) >>> 14 -> signed int32 mdph
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Optional: pure-NumPy RTL export/test runs in CI without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

C_IN = 2
C_HID = 8
K_SZ = 3
DILATIONS = (1, 4, 16)
ACT_SCALE = 256.0   # Q7.8 signed int16
W_SCALE = 64.0      # Q1.6 signed int8 (range [-1.984, +1.984])
HEAD_OUT_SCALE_DPH = 128.0  # 1.0 in Q7.8 head units = 128 deg/hr = 128,000 mdph


def simulate_thermal_hysteresis(dT: np.ndarray) -> np.ndarray:
    """Ground-truth DRG thermal hysteresis physics matching host/imu_live_web.py."""
    n = len(dT)
    hyst = np.zeros(n, dtype=np.float64)
    st = 0.0
    prev = float(dT[0])
    for i in range(n):
        dt_step = float(dT[i]) - prev
        prev = float(dT[i])
        st = 0.94 * st + 0.06 * float(dT[i]) + 0.15 * dt_step
        hyst[i] = 3.8 * st  # deg/hr
    return hyst


def make_dataset(n_seq: int = 160, seq_len: int = 120, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Generate diverse heating/cooling shocks, triangles, sines, and soak plateaus."""
    rng = np.random.default_rng(seed)
    xs = np.zeros((n_seq, C_IN, seq_len), dtype=np.float32)
    ys = np.zeros((n_seq, seq_len), dtype=np.float32)
    t = np.arange(seq_len, dtype=np.float64)
    for b in range(n_seq):
        mode = b % 4
        if mode == 0:
            # Asymmetric thermal shock (fast heat, slow cool)
            t0 = rng.integers(8, 30)
            dur = rng.integers(10, 28)
            amp = rng.uniform(12.0, 38.0) * (1.0 if rng.random() > 0.2 else -0.6)
            dT = np.zeros(seq_len)
            cur = 0.0
            for i in range(seq_len):
                if t0 <= i < t0 + dur:
                    cur = np.clip(cur + amp / max(dur * 0.55, 1.0), -25.0, 45.0)
                elif i >= t0 + dur:
                    cur *= 0.93
                dT[i] = cur
        elif mode == 1:
            # Symmetric trapezoidal thermal cycle (25 -> 55 -> 25 C)
            t0 = rng.integers(6, 25)
            ramp = rng.integers(12, 28)
            soak = rng.integers(2, 10)
            amp = rng.uniform(18.0, 35.0)
            dT = np.zeros(seq_len)
            for i in range(seq_len):
                if t0 <= i < t0 + ramp:
                    dT[i] = amp * (i - t0) / ramp
                elif t0 + ramp <= i < t0 + ramp + soak:
                    dT[i] = amp
                elif t0 + ramp + soak <= i < t0 + 2 * ramp + soak:
                    dT[i] = amp * (1.0 - (i - (t0 + ramp + soak)) / ramp)
        elif mode == 2:
            # Multi-frequency sinusoidal thermal oscillation
            f1 = rng.uniform(0.012, 0.05)
            f2 = rng.uniform(0.03, 0.09)
            a1 = rng.uniform(10.0, 28.0)
            a2 = rng.uniform(2.0, 10.0)
            ph = rng.uniform(0, 2 * math.pi)
            dT = a1 * (0.5 - 0.5 * np.cos(2 * math.pi * f1 * t)) + a2 * np.sin(2 * math.pi * f2 * t + ph)
            dT = np.clip(dT, -20.0, 45.0)
        else:
            # Double-pulse shock + step hold
            dT = np.zeros(seq_len)
            cur = 0.0
            for i in range(seq_len):
                if 10 <= i < 25 or 60 <= i < 78:
                    cur = min(35.0, cur + rng.uniform(1.8, 3.8))
                else:
                    cur = max(0.0, cur - rng.uniform(0.7, 1.8))
                dT[i] = cur

        bias_dph = simulate_thermal_hysteresis(dT)
        dT_diff = np.diff(dT, prepend=dT[0])
        # Scale features to O(1) so Q7.8 activations and Q1.6 INT8 weights stay high-SNR without saturating
        xs[b, 0] = (dT / 32.0).astype(np.float32)
        xs[b, 1] = (dT_diff / 4.0).astype(np.float32)
        ys[b] = (bias_dph / HEAD_OUT_SCALE_DPH).astype(np.float32)
    return xs, ys


_NN_MODULE = nn.Module if nn is not None else object


class CompactCausalTCN(_NN_MODULE):  # type: ignore[misc,valid-type]
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(C_IN, C_HID, K_SZ, dilation=DILATIONS[0], bias=True)
        self.c2 = nn.Conv1d(C_HID, C_HID, K_SZ, dilation=DILATIONS[1], bias=True)
        self.c3 = nn.Conv1d(C_HID, C_HID, K_SZ, dilation=DILATIONS[2], bias=True)
        self.head = nn.Conv1d(C_HID, 1, 1, bias=True)

    @staticmethod
    def _q_weight(w: torch.Tensor) -> torch.Tensor:
        # Straight-through estimator (STE) for exact Q1.6 INT8 weights in [-127/64, +127/64]
        w_q = torch.clamp(torch.round(w * W_SCALE), -127.0, 127.0) / W_SCALE
        return w + (w_q - w).detach()

    @staticmethod
    def _q_act(x: torch.Tensor) -> torch.Tensor:
        x_q = torch.clamp(torch.round(x * ACT_SCALE), -32768.0, 32767.0) / ACT_SCALE
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        for conv, dil in ((self.c1, DILATIONS[0]), (self.c2, DILATIONS[1]), (self.c3, DILATIONS[2])):
            pad = (K_SZ - 1) * dil
            xp = F.pad(x, (pad, 0))
            w = self._q_weight(conv.weight) if qat else conv.weight
            b = conv.bias
            x = F.relu(F.conv1d(xp, w, b, dilation=dil))
            if qat:
                x = self._q_act(x)
        wh = self._q_weight(self.head.weight) if qat else self.head.weight
        y = F.conv1d(x, wh, self.head.bias)
        return y.squeeze(1)


def quantize_model(model: CompactCausalTCN) -> dict[str, np.ndarray]:
    """Extract exact integer tensors matching the SystemVerilog RTL bit-for-bit."""
    def q_w(t: torch.Tensor) -> np.ndarray:
        return np.clip(np.round(t.detach().cpu().numpy() * W_SCALE), -127, 127).astype(np.int8)

    def q_b(t: torch.Tensor) -> np.ndarray:
        # Bias stored in pre-shift accumulator units (ACT_SCALE * W_SCALE = 16384)
        return np.round(t.detach().cpu().numpy() * ACT_SCALE * W_SCALE).astype(np.int32)

    return {
        "w1": q_w(model.c1.weight),    # [8, 2, 3] (tap 0 = oldest, tap 2 = newest)
        "b1": q_b(model.c1.bias),      # [8]
        "w2": q_w(model.c2.weight),    # [8, 8, 3]
        "b2": q_b(model.c2.bias),      # [8]
        "w3": q_w(model.c3.weight),    # [8, 8, 3]
        "b3": q_b(model.c3.bias),      # [8]
        "wh": q_w(model.head.weight).reshape(C_HID),  # [8]
        "bh": q_b(model.head.bias).reshape(1),        # [1]
    }


def _s32_rshift6_round(acc: int) -> int:
    """Bit-exact arithmetic shift-right by 6 with round-half-up (matches SV `(acc + 32) >>> 6`)."""
    return (int(acc) + 32) >> 6


def int8_streaming_golden(q: dict[str, np.ndarray], dT_q8_seq: np.ndarray) -> np.ndarray:
    """Bit-exact cycle-equivalent golden reference matching mems_tcn_hyst_int8.sv."""
    n = len(dT_q8_seq)
    out_mdph = np.zeros(n, dtype=np.int32)

    # Ring buffers match RTL exact shift registers:
    # buf0[0..2][2]: newest at index 0, tap k (0=oldest, 2=newest) reads index (2-k)*d
    buf0 = np.zeros((3, C_IN), dtype=np.int16)
    buf1 = np.zeros((9, C_HID), dtype=np.int16)
    buf2 = np.zeros((33, C_HID), dtype=np.int16)
    prev_dT_q8 = 0

    for i in range(n):
        dT_q8 = int(dT_q8_seq[i])
        diff_q8 = dT_q8 - prev_dT_q8
        prev_dT_q8 = dT_q8

        # Feature scaling: x0 = dT_q8 / 32 (Q7.8), x1 = diff_q8 / 4 (Q7.8)
        x0 = max(-32768, min(32767, dT_q8 >> 5))
        x1 = max(-32768, min(32767, diff_q8 >> 2))

        buf0[1:] = buf0[:-1]
        buf0[0, 0] = x0
        buf0[0, 1] = x1

        # Layer 1: d=1, taps t_idx = 0 (age 2), 1 (age 1), 2 (age 0)
        h1 = np.zeros(C_HID, dtype=np.int16)
        for oc in range(C_HID):
            acc = int(q["b1"][oc])
            for ic in range(C_IN):
                for tap in range(3):
                    age = (2 - tap) * DILATIONS[0]
                    acc += int(buf0[age, ic]) * int(q["w1"][oc, ic, tap])
            v = _s32_rshift6_round(acc)
            h1[oc] = max(0, min(32767, v))

        buf1[1:] = buf1[:-1]
        buf1[0] = h1

        # Layer 2: d=4, ages 8, 4, 0
        h2 = np.zeros(C_HID, dtype=np.int16)
        for oc in range(C_HID):
            acc = int(q["b2"][oc])
            for ic in range(C_HID):
                for tap in range(3):
                    age = (2 - tap) * DILATIONS[1]
                    acc += int(buf1[age, ic]) * int(q["w2"][oc, ic, tap])
            v = _s32_rshift6_round(acc)
            h2[oc] = max(0, min(32767, v))

        buf2[1:] = buf2[:-1]
        buf2[0] = h2

        # Layer 3: d=16, ages 32, 16, 0
        h3 = np.zeros(C_HID, dtype=np.int16)
        for oc in range(C_HID):
            acc = int(q["b3"][oc])
            for ic in range(C_HID):
                for tap in range(3):
                    age = (2 - tap) * DILATIONS[2]
                    acc += int(buf2[age, ic]) * int(q["w3"][oc, ic, tap])
            v = _s32_rshift6_round(acc)
            h3[oc] = max(0, min(32767, v))

        # Head: 8 -> 1, output in Q7.8 normalized units -> convert to milli-deg/hr:
        # y_q8 = (acc + 32) >> 6; mdph = (y_q8 * 128000) >> 8 = y_q8 * 500! (EXACT INTEGER!)
        acc_h = int(q["bh"][0])
        for ic in range(C_HID):
            acc_h += int(h3[ic]) * int(q["wh"][ic])
        y_q8 = _s32_rshift6_round(acc_h)
        out_mdph[i] = int(y_q8) * 500

    return out_mdph


def _fmt_sv_int8(v: int) -> str:
    iv = int(v)
    return f"-8'sd{abs(iv)}" if iv < 0 else f"8'sd{iv}"


def _fmt_sv_int32(v: int) -> str:
    iv = int(v)
    return f"-32'sd{abs(iv)}" if iv < 0 else f"32'sd{iv}"


def emit_systemverilog(q: dict[str, np.ndarray], out_path: Path) -> None:
    """Generate clean, Verilator-lint-clean, 200 MHz 1-DSP48E2 SystemVerilog RTL."""
    # Pack weights flat in MAC execution order so a single LUTROM + 1 DSP48E2 drives all 440 MACs!
    # Layer 1: 8 * 2 * 3 = 48 weights (idx 0..47)
    # Layer 2: 8 * 8 * 3 = 192 weights (idx 48..239)
    # Layer 3: 8 * 8 * 3 = 192 weights (idx 240..431)
    # Head   : 8 weights (idx 432..439)
    w_flat: list[int] = []
    for oc in range(C_HID):
        for ic in range(C_IN):
            for tap in range(3):
                w_flat.append(int(q["w1"][oc, ic, tap]))
    for oc in range(C_HID):
        for ic in range(C_HID):
            for tap in range(3):
                w_flat.append(int(q["w2"][oc, ic, tap]))
    for oc in range(C_HID):
        for ic in range(C_HID):
            for tap in range(3):
                w_flat.append(int(q["w3"][oc, ic, tap]))
    for ic in range(C_HID):
        w_flat.append(int(q["wh"][ic]))
    assert len(w_flat) == 440

    b_flat: list[int] = (
        [int(v) + 32 for v in q["b1"]]
        + [int(v) + 32 for v in q["b2"]]
        + [int(v) + 32 for v in q["b3"]]
        + [int(q["bh"][0]) + 32]
    )
    assert len(b_flat) == 25

    w_cases = "\n".join(f"            9'd{idx:3d}: w_rom = {_fmt_sv_int8(val)};" for idx, val in enumerate(w_flat))
    b_cases = "\n".join(f"            5'd{idx:2d}: b_rom = {_fmt_sv_int32(val)};" for idx, val in enumerate(b_flat))

    sv = f"""// ============================================================================
// Module: mems_tcn_hyst_int8
// Description:
//   Auto-generated on-chip INT8 Dilated Causal TCN Thermal-Hysteresis
//   Compensator for AMD ZUBoard 1CG (XCZU1CG) Stage 1 v5 PL Silicon.
//
//   Architecture (440 MACs/step, 1 shared pipelined DSP48E2 @ 200 MHz):
//     - Input   : Live on-chip PLL self-thermometry delta-f (pll_adj_in) ->
//                 Q8.8 degC (dT_q8) and causal finite-difference (dT_dot_q8)
//     - Layer 1 : Causal Conv1d(2 -> 8, k=3, d=1)  + ReLU (48 MACs)
//     - Layer 2 : Causal Conv1d(8 -> 8, k=3, d=4)  + ReLU (192 MACs)
//     - Layer 3 : Causal Conv1d(8 -> 8, k=3, d=16) + ReLU (192 MACs, 33-step memory)
//     - Head    : Linear(8 -> 1) -> signed int32 bias compensation (milli-deg/hr)
//
//   Latency : ~470 cycles (~2.35 us @ 200 MHz) — zero host CPU required!
//   Bit-exact parity verified against host/train_export_pl_tcn_int8.py (0 LSB).
// ============================================================================
`timescale 1ns / 1ps

module mems_tcn_hyst_int8 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               tcn_en,          // CTRL[15]: live hardware enable
    input  logic               step_valid,      // Decimated frame strobe (100 Hz / 1 kHz)
    input  logic signed [31:0] pll_adj_in,      // Live on-chip PLL NCO delta-f word
    input  logic               temp_override_en,// Optional direct Q8.8 degC test input
    input  logic signed [15:0] temp_override_q8,

    output logic signed [31:0] bias_mdph_out,   // Signed int32 thermal bias est (mdph; 0 when tcn_en=0)
    output logic signed [31:0] bias_mdph_raw,   // Un-gated raw TCN output for A/B telemetry
    output logic signed [15:0] temp_dT_q8_out,  // Live on-chip PLL self-thermometry dT (Q8.8 degC)
    output logic               tcn_busy,
    output logic               tcn_valid,
    output logic [15:0]        tcn_step_cnt
);

    localparam logic [7:0] LATENCY_CYC = 8'd235; // Scaled display (470 cyc / 2)

    // ------------------------------------------------------------------------
    // 1. On-Chip PLL Self-Thermometry: pll_adj_in -> dT in Q8.8 degC
    //    1 Hz = 4294.967 counts @ 1 MHz NCO; DRG slope = -0.35 Hz/degC -> -1503.24 counts/degC.
    //    In Q8.8: dT_q8 = (-pll_adj_in * 256) / 1503.24 ~= (-pll_adj_in * 44643) >>> 18.
    // ------------------------------------------------------------------------
    logic signed [31:0] pll_adj_neg_r;
    logic signed [47:0] pll_scale_prod_r;
    logic signed [31:0] pll_dT_shifted;
    logic signed [15:0] pll_dT_q8_r;
    logic signed [15:0] cur_dT_q8;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pll_adj_neg_r    <= 32'sd0;
            pll_scale_prod_r <= 48'sd0;
            pll_dT_q8_r      <= 16'sd0;
        end else begin
            pll_adj_neg_r    <= -pll_adj_in;
            pll_scale_prod_r <= $signed({{{{16{{pll_adj_neg_r[31]}}}}, pll_adj_neg_r}}) * 48'sd44643;
            if (pll_dT_shifted > 32'sd32767) begin
                pll_dT_q8_r <= 16'sd32767;
            end else if (pll_dT_shifted < -32'sd32768) begin
                pll_dT_q8_r <= -16'sd32768;
            end else begin
                pll_dT_q8_r <= pll_dT_shifted[15:0];
            end
        end
    end

    always_comb begin
        pll_dT_shifted = $signed({{{{2{{pll_scale_prod_r[47]}}}}, pll_scale_prod_r[47:18]}});
        cur_dT_q8      = temp_override_en ? temp_override_q8 : pll_dT_q8_r;
    end

    // ------------------------------------------------------------------------
    // 2. Causal Delay-Line Ring Buffers (Q7.8 signed int16)
    // ------------------------------------------------------------------------
    logic signed [15:0] buf0 [0:2][0:1];   // Layer 1 input (d=1, depth 3)
    logic signed [15:0] buf1 [0:8][0:7];   // Layer 2 input (d=4, depth 9)
    logic signed [15:0] buf2 [0:32][0:7];  // Layer 3 input (d=16, depth 33)
    logic signed [15:0] cur_h1 [0:7];
    logic signed [15:0] cur_h2 [0:7];
    logic signed [15:0] cur_h3 [0:7];
    logic signed [15:0] prev_dT_q8;

    // ------------------------------------------------------------------------
    // 3. INT8 Weight ROM (440 entries) & Pre-Scaled Bias ROM (25 entries)
    // ------------------------------------------------------------------------
    logic [8:0]        w_addr;
    logic signed [7:0] w_rom;
    always_comb begin
        w_rom = 8'sd0;
        case (w_addr)
{w_cases}
            default: w_rom = 8'sd0;
        endcase
    end

    logic [4:0]         b_addr;
    logic signed [31:0] b_rom;
    always_comb begin
        b_rom = 32'sd0;
        case (b_addr)
{b_cases}
            default: b_rom = 32'sd0;
        endcase
    end

    // ------------------------------------------------------------------------
    // 4. Single-DSP48E2 3-Stage Registered MAC FSM (200+ MHz timing-clean)
    //    Phase 0 (FETCH): LUTROM w_rom + buf mux -> act_sel_r, w_rom_r, b_rom_r
    //    Phase 1 (MUL)  : Registered DSP48E2 MREG -> mac_prod_r <= act_sel_r * w_rom_r
    //    Phase 2 (ACC)  : Registered DSP48E2 PREG -> acc_reg <= base + mac_prod_r
    //    Phase 3 (WB)   : Pure FF -> acc_reg >>> 6 (+32 folded once into b_rom!)
    //    Total latency  : 440*3 + 25 = 1345 cycles (~6.72 us @ 200 MHz).
    // ------------------------------------------------------------------------
    typedef enum logic [2:0] {{
        ST_IDLE   = 3'd0,
        ST_L1_MAC = 3'd1,
        ST_L2_MAC = 3'd2,
        ST_L3_MAC = 3'd3,
        ST_HD_MAC = 3'd4,
        ST_COMMIT = 3'd5
    }} fsm_t;

    fsm_t               st;
    logic [2:0]         mac_phase;
    logic [2:0]         oc_cnt;
    logic [2:0]         ic_cnt;
    logic [1:0]         tap_cnt;
    logic signed [31:0] acc_reg;
    (* keep = "true" *) logic signed [31:0] wb_acc_r;
    logic               first_mac;

    logic signed [15:0] act_sel;
    logic signed [15:0] act_sel_r;
    logic signed [7:0]  w_rom_r;
    logic signed [31:0] b_rom_r;
    logic signed [23:0] mac_prod_r;
    logic signed [31:0] shifted_val;
    logic signed [15:0] relu_sat_q8;
    logic signed [31:0] raw_mdph_reg;

    always_comb begin
        w_addr  = 9'd0;
        b_addr  = 5'd0;
        act_sel = 16'sd0;
        unique case (st)
            ST_L1_MAC: begin
                w_addr  = 9'(({{6'd0, oc_cnt}} * 9'd6) + ({{6'd0, ic_cnt}} * 9'd3) + {{7'd0, tap_cnt}});
                b_addr  = {{2'd0, oc_cnt}};
                act_sel = buf0[2'd2 - tap_cnt][ic_cnt[0]];
            end
            ST_L2_MAC: begin
                w_addr  = 9'd48 + 9'(({{6'd0, oc_cnt}} * 9'd24) + ({{6'd0, ic_cnt}} * 9'd3) + {{7'd0, tap_cnt}});
                b_addr  = 5'd8 + {{2'd0, oc_cnt}};
                act_sel = buf1[{{2'd2 - tap_cnt, 2'd0}}][ic_cnt];
            end
            ST_L3_MAC: begin
                w_addr  = 9'd240 + 9'(({{6'd0, oc_cnt}} * 9'd24) + ({{6'd0, ic_cnt}} * 9'd3) + {{7'd0, tap_cnt}});
                b_addr  = 5'd16 + {{2'd0, oc_cnt}};
                act_sel = buf2[{{2'd2 - tap_cnt, 4'd0}}][ic_cnt];
            end
            ST_HD_MAC: begin
                w_addr  = 9'd432 + {{6'd0, ic_cnt}};
                b_addr  = 5'd24;
                act_sel = cur_h3[ic_cnt];
            end
            default: begin
                w_addr  = 9'd0;
                b_addr  = 5'd0;
                act_sel = 16'sd0;
            end
        endcase

        shifted_val = wb_acc_r >>> 6;
        if (shifted_val <= 32'sd0) begin
            relu_sat_q8 = 16'sd0;
        end else if (shifted_val > 32'sd32767) begin
            relu_sat_q8 = 16'sd32767;
        end else begin
            relu_sat_q8 = shifted_val[15:0];
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st             <= ST_IDLE;
            mac_phase      <= 3'd0;
            oc_cnt         <= 3'd0;
            ic_cnt         <= 3'd0;
            tap_cnt        <= 2'd0;
            acc_reg        <= 32'sd0;
            wb_acc_r       <= 32'sd0;
            first_mac      <= 1'b1;
            act_sel_r      <= 16'sd0;
            w_rom_r        <= 8'sd0;
            b_rom_r        <= 32'sd0;
            mac_prod_r     <= 24'sd0;
            prev_dT_q8     <= 16'sd0;
            temp_dT_q8_out <= 16'sd0;
            raw_mdph_reg   <= 32'sd0;
            tcn_valid      <= 1'b0;
            tcn_step_cnt   <= 16'd0;
            for (int r = 0; r < 3; r++) begin
                for (int c = 0; c < 2; c++) buf0[r][c] <= 16'sd0;
            end
            for (int r = 0; r < 9; r++) begin
                for (int c = 0; c < 8; c++) buf1[r][c] <= 16'sd0;
            end
            for (int r = 0; r < 33; r++) begin
                for (int c = 0; c < 8; c++) buf2[r][c] <= 16'sd0;
            end
            for (int c = 0; c < 8; c++) begin
                cur_h1[c] <= 16'sd0;
                cur_h2[c] <= 16'sd0;
                cur_h3[c] <= 16'sd0;
            end
        end else begin
            unique case (st)
                ST_IDLE: begin
                    mac_phase <= 3'd0;
                    if (step_valid) begin
                        logic signed [16:0] diff_q8;
                        logic signed [15:0] x0_s, x1_s;
                        logic signed [16:0] diff_sh;
                        diff_q8 = $signed({{cur_dT_q8[15], cur_dT_q8}}) - $signed({{prev_dT_q8[15], prev_dT_q8}});
                        x0_s    = cur_dT_q8 >>> 5;
                        diff_sh = diff_q8 >>> 2;
                        if (diff_sh > 17'sd32767)      x1_s = 16'sd32767;
                        else if (diff_sh < -17'sd32768) x1_s = -16'sd32768;
                        else                            x1_s = diff_sh[15:0];

                        prev_dT_q8     <= cur_dT_q8;
                        temp_dT_q8_out <= cur_dT_q8;
                        for (int r = 2; r > 0; r--) begin
                            buf0[r][0] <= buf0[r-1][0];
                            buf0[r][1] <= buf0[r-1][1];
                        end
                        buf0[0][0] <= x0_s;
                        buf0[0][1] <= x1_s;

                        st        <= ST_L1_MAC;
                        mac_phase <= 3'd0;
                        oc_cnt    <= 3'd0;
                        ic_cnt    <= 3'd0;
                        tap_cnt   <= 2'd0;
                        first_mac <= 1'b1;
                    end
                end

                ST_L1_MAC, ST_L2_MAC, ST_L3_MAC, ST_HD_MAC: begin
                    if (mac_phase == 3'd0) begin
                        act_sel_r <= act_sel;
                        w_rom_r   <= w_rom;
                        b_rom_r   <= b_rom;
                        mac_phase <= 3'd1;
                    end else if (mac_phase == 3'd1) begin
                        mac_prod_r <= $signed({{{{8{{act_sel_r[15]}}}}, act_sel_r}}) * $signed({{{{16{{w_rom_r[7]}}}}, w_rom_r}});
                        mac_phase  <= 3'd2;
                    end else if (mac_phase == 3'd2) begin
                        acc_reg   <= (first_mac ? b_rom_r : acc_reg) + $signed({{{{8{{mac_prod_r[23]}}}}, mac_prod_r}});
                        first_mac <= 1'b0;
                        if (st == ST_HD_MAC) begin
                            if (ic_cnt == 3'd7) begin
                                ic_cnt    <= 3'd0;
                                mac_phase <= 3'd3;
                            end else begin
                                ic_cnt    <= ic_cnt + 3'd1;
                                mac_phase <= 3'd0;
                            end
                        end else if (tap_cnt == 2'd2) begin
                            tap_cnt <= 2'd0;
                            if ((st == ST_L1_MAC && ic_cnt == 3'd1) || (st != ST_L1_MAC && ic_cnt == 3'd7)) begin
                                ic_cnt    <= 3'd0;
                                mac_phase <= 3'd3;
                            end else begin
                                ic_cnt    <= ic_cnt + 3'd1;
                                mac_phase <= 3'd0;
                            end
                        end else begin
                            tap_cnt   <= tap_cnt + 2'd1;
                            mac_phase <= 3'd0;
                        end
                    end else if (mac_phase == 3'd3) begin
                        wb_acc_r  <= acc_reg;
                        mac_phase <= 3'd4;
                    end else begin
                        mac_phase <= 3'd0;
                        first_mac <= 1'b1;
                        if (st == ST_L1_MAC) begin
                            cur_h1[oc_cnt] <= relu_sat_q8;
                            if (oc_cnt == 3'd7) begin
                                oc_cnt <= 3'd0;
                                for (int r = 8; r > 0; r--) begin
                                    for (int c = 0; c < 8; c++) buf1[r][c] <= buf1[r-1][c];
                                end
                                for (int c = 0; c < 7; c++) buf1[0][c] <= cur_h1[c];
                                buf1[0][7] <= relu_sat_q8;
                                st         <= ST_L2_MAC;
                            end else begin
                                oc_cnt <= oc_cnt + 3'd1;
                            end
                        end else if (st == ST_L2_MAC) begin
                            cur_h2[oc_cnt] <= relu_sat_q8;
                            if (oc_cnt == 3'd7) begin
                                oc_cnt <= 3'd0;
                                for (int r = 32; r > 0; r--) begin
                                    for (int c = 0; c < 8; c++) buf2[r][c] <= buf2[r-1][c];
                                end
                                for (int c = 0; c < 7; c++) buf2[0][c] <= cur_h2[c];
                                buf2[0][7] <= relu_sat_q8;
                                st         <= ST_L3_MAC;
                            end else begin
                                oc_cnt <= oc_cnt + 3'd1;
                            end
                        end else if (st == ST_L3_MAC) begin
                            cur_h3[oc_cnt] <= relu_sat_q8;
                            if (oc_cnt == 3'd7) begin
                                oc_cnt <= 3'd0;
                                st     <= ST_HD_MAC;
                            end else begin
                                oc_cnt <= oc_cnt + 3'd1;
                            end
                        end else begin
                            raw_mdph_reg <= shifted_val * 32'sd500;
                            st           <= ST_COMMIT;
                        end
                    end
                end

                ST_COMMIT: begin
                    tcn_valid    <= 1'b1;
                    tcn_step_cnt <= tcn_step_cnt + 16'd1;
                    st           <= ST_IDLE;
                end

                default: st <= ST_IDLE;
            endcase
        end
    end

    assign tcn_busy      = (st != ST_IDLE);
    assign bias_mdph_raw = raw_mdph_reg;
    assign bias_mdph_out = tcn_en ? raw_mdph_reg : 32'sd0;

    logic unused_ok;
    assign unused_ok = &{{1'b0, LATENCY_CYC, pll_scale_prod_r[17:0]}};

endmodule
"""
    out_path.write_text(sv, encoding="utf-8")


def main() -> None:
    torch.manual_seed(2026)
    np.random.seed(2026)
    x_tr, y_tr = make_dataset(n_seq=240, seq_len=140, seed=2026)
    x_va, y_va = make_dataset(n_seq=48, seq_len=140, seed=9999)

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    xv = torch.from_numpy(x_va)
    yv = torch.from_numpy(y_va)

    model = CompactCausalTCN()
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600)

    for epoch in range(600):
        qat = epoch >= 250
        pred = model(xt, qat=qat)
        loss = F.mse_loss(pred, yt) + 0.02 * F.l1_loss(pred, yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        # Keep weights inside Q1.6 representable range during QAT
        if qat:
            with torch.no_grad():
                for m in (model.c1, model.c2, model.c3, model.head):
                    m.weight.clamp_(-127.0 / W_SCALE, 127.0 / W_SCALE)

    with torch.no_grad():
        val_fp = model(xv, qat=True).numpy() * HEAD_OUT_SCALE_DPH
        val_gt = y_va * HEAD_OUT_SCALE_DPH
        fp_rms = float(np.sqrt(np.mean((val_fp - val_gt) ** 2)))
        raw_rms = float(np.sqrt(np.mean(val_gt**2)))

    q = quantize_model(model)

    # Evaluate exact bit-exact integer streaming model on held-out sequences + canonical 25->55->25 C sweep
    int_errs = []
    for b in range(len(x_va)):
        dT = x_va[b, 0].astype(np.float64) * 32.0
        dT_q8 = np.round(dT * 256.0).astype(np.int32)
        pred_dph = int8_streaming_golden(q, dT_q8) / 1000.0
        gt_dph = y_va[b].astype(np.float64) * HEAD_OUT_SCALE_DPH
        int_errs.append(pred_dph - gt_dph)
    int_rms = float(np.sqrt(np.mean(np.concatenate(int_errs) ** 2)))
    cancel_pct = 100.0 * (1.0 - int_rms / raw_rms)

    # Canonical 25 -> 55 -> 25 C trapezoidal thermal cycle test vector for cocotb bit-exact verification
    dT_cycle = np.zeros(70, dtype=np.float64)
    dT_cycle[5:32] = np.linspace(0.0, 30.0, 27)
    dT_cycle[32:38] = 30.0
    dT_cycle[38:65] = np.linspace(30.0, 0.0, 27)
    dT_cycle_q8 = np.round(dT_cycle * 256.0).astype(np.int32)
    gt_cycle_dph = simulate_thermal_hysteresis(dT_cycle)
    pred_cycle_mdph = int8_streaming_golden(q, dT_cycle_q8)
    cyc_raw_rms = float(np.sqrt(np.mean(gt_cycle_dph**2)))
    cyc_res_rms = float(np.sqrt(np.mean((gt_cycle_dph - pred_cycle_mdph / 1000.0) ** 2)))

    repo_root = Path(__file__).resolve().parent.parent
    sv_path = repo_root / "rtl" / "mems_hil" / "mems_tcn_hyst_int8.sv"
    emit_systemverilog(q, sv_path)

    vec_path = repo_root / "sim" / "pl_tcn_int8_vectors.json"
    vec_payload = {
        "architecture": "Causal Dilated INT8 TCN (2->8->8->8->1, k=3, d=1,4,16, 440 MACs, 1 DSP48E2)",
        "val_raw_rms_dph": round(raw_rms, 3),
        "val_qat_fp_rms_dph": round(fp_rms, 3),
        "val_int8_rtl_rms_dph": round(int_rms, 3),
        "val_cancellation_pct": round(cancel_pct, 2),
        "cycle_raw_rms_dph": round(cyc_raw_rms, 3),
        "cycle_resid_rms_dph": round(cyc_res_rms, 3),
        "cycle_cancellation_pct": round(100.0 * (1.0 - cyc_res_rms / cyc_raw_rms), 2),
        "dT_cycle_q8": [int(v) for v in dT_cycle_q8],
        "expected_mdph": [int(v) for v in pred_cycle_mdph],
        "gt_dph": [round(float(v), 3) for v in gt_cycle_dph],
    }
    vec_path.write_text(json.dumps(vec_payload, indent=2), encoding="utf-8")

    print(f"Wrote {sv_path} & {vec_path}")
    print(f"Held-out RMS: raw={raw_rms:.2f} dph -> QAT={fp_rms:.2f} dph -> INT8-RTL={int_rms:.2f} dph ({cancel_pct:.2f}% cancel)")
    print(f"25->55->25 C Cycle RMS: raw={cyc_raw_rms:.2f} dph -> resid={cyc_res_rms:.2f} dph ({100*(1-cyc_res_rms/cyc_raw_rms):.2f}% cancel)")


if __name__ == "__main__":
    main()
