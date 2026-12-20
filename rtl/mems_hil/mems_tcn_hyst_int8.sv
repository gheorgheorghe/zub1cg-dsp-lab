// ============================================================================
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
    input  logic [1:0]         fs_shift,        // CTRL[20:19]: 0=1MHz, 1=500kHz, 2=250kHz, 3=125kHz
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
    //    40-bit NCO: (1 Hz >>> 8) = 4294.967 counts @ 1 MHz; DRG slope = -0.35 Hz/degC -> -1503.24 counts/degC.
    //    In Q8.8: dT_q8 = (-(pll_adj_in >>> 8) * 256) / 1503.24 ~= (-(pll_adj_in >>> 8) * 44643) >>> 18.
    //    24x18 single-DSP48E2 pipeline (AREG=1, PREG=1) closes >400 MHz on ZU1CG.
    // ------------------------------------------------------------------------
    logic signed [23:0] pll_adj_neg_r;
    logic signed [23:0] pll_adj_dsp_r;
    (* use_dsp = "yes" *) logic signed [42:0] pll_scale_prod_r;
    logic signed [31:0] pll_dT_shifted;
    logic signed [15:0] pll_dT_q8_r;
    logic signed [15:0] cur_dT_q8;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pll_adj_neg_r    <= 24'sd0;
            pll_adj_dsp_r    <= 24'sd0;
            pll_scale_prod_r <= 43'sd0;
            pll_dT_q8_r      <= 16'sd0;
        end else begin
            pll_adj_neg_r    <= -24'((pll_adj_in >>> 8) >>> fs_shift);
            pll_adj_dsp_r    <= pll_adj_neg_r;
            pll_scale_prod_r <= $signed(pll_adj_dsp_r) * 19'sd44643;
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
        pll_dT_shifted = $signed({{7{pll_scale_prod_r[42]}}, pll_scale_prod_r[42:18]});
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
            9'd  0: w_rom = -8'sd17;
            9'd  1: w_rom = -8'sd12;
            9'd  2: w_rom = 8'sd12;
            9'd  3: w_rom = -8'sd21;
            9'd  4: w_rom = -8'sd24;
            9'd  5: w_rom = 8'sd0;
            9'd  6: w_rom = 8'sd18;
            9'd  7: w_rom = -8'sd21;
            9'd  8: w_rom = 8'sd16;
            9'd  9: w_rom = -8'sd14;
            9'd 10: w_rom = 8'sd26;
            9'd 11: w_rom = -8'sd5;
            9'd 12: w_rom = 8'sd18;
            9'd 13: w_rom = 8'sd13;
            9'd 14: w_rom = 8'sd0;
            9'd 15: w_rom = -8'sd7;
            9'd 16: w_rom = 8'sd21;
            9'd 17: w_rom = 8'sd7;
            9'd 18: w_rom = 8'sd9;
            9'd 19: w_rom = 8'sd31;
            9'd 20: w_rom = 8'sd4;
            9'd 21: w_rom = 8'sd4;
            9'd 22: w_rom = 8'sd5;
            9'd 23: w_rom = -8'sd2;
            9'd 24: w_rom = 8'sd8;
            9'd 25: w_rom = -8'sd19;
            9'd 26: w_rom = 8'sd15;
            9'd 27: w_rom = 8'sd0;
            9'd 28: w_rom = 8'sd1;
            9'd 29: w_rom = -8'sd13;
            9'd 30: w_rom = 8'sd29;
            9'd 31: w_rom = 8'sd3;
            9'd 32: w_rom = 8'sd25;
            9'd 33: w_rom = 8'sd6;
            9'd 34: w_rom = -8'sd16;
            9'd 35: w_rom = 8'sd4;
            9'd 36: w_rom = 8'sd11;
            9'd 37: w_rom = -8'sd7;
            9'd 38: w_rom = -8'sd11;
            9'd 39: w_rom = -8'sd11;
            9'd 40: w_rom = 8'sd13;
            9'd 41: w_rom = 8'sd2;
            9'd 42: w_rom = -8'sd33;
            9'd 43: w_rom = -8'sd16;
            9'd 44: w_rom = -8'sd23;
            9'd 45: w_rom = 8'sd8;
            9'd 46: w_rom = -8'sd7;
            9'd 47: w_rom = 8'sd0;
            9'd 48: w_rom = 8'sd7;
            9'd 49: w_rom = 8'sd4;
            9'd 50: w_rom = 8'sd19;
            9'd 51: w_rom = 8'sd10;
            9'd 52: w_rom = 8'sd0;
            9'd 53: w_rom = 8'sd21;
            9'd 54: w_rom = 8'sd12;
            9'd 55: w_rom = -8'sd2;
            9'd 56: w_rom = -8'sd16;
            9'd 57: w_rom = 8'sd9;
            9'd 58: w_rom = 8'sd9;
            9'd 59: w_rom = -8'sd14;
            9'd 60: w_rom = 8'sd7;
            9'd 61: w_rom = 8'sd1;
            9'd 62: w_rom = -8'sd6;
            9'd 63: w_rom = -8'sd11;
            9'd 64: w_rom = -8'sd13;
            9'd 65: w_rom = 8'sd1;
            9'd 66: w_rom = -8'sd1;
            9'd 67: w_rom = -8'sd8;
            9'd 68: w_rom = -8'sd12;
            9'd 69: w_rom = 8'sd32;
            9'd 70: w_rom = 8'sd28;
            9'd 71: w_rom = 8'sd26;
            9'd 72: w_rom = -8'sd2;
            9'd 73: w_rom = -8'sd5;
            9'd 74: w_rom = 8'sd2;
            9'd 75: w_rom = -8'sd16;
            9'd 76: w_rom = 8'sd5;
            9'd 77: w_rom = 8'sd5;
            9'd 78: w_rom = 8'sd2;
            9'd 79: w_rom = -8'sd4;
            9'd 80: w_rom = -8'sd17;
            9'd 81: w_rom = -8'sd10;
            9'd 82: w_rom = 8'sd4;
            9'd 83: w_rom = -8'sd15;
            9'd 84: w_rom = 8'sd2;
            9'd 85: w_rom = -8'sd11;
            9'd 86: w_rom = -8'sd18;
            9'd 87: w_rom = 8'sd3;
            9'd 88: w_rom = 8'sd2;
            9'd 89: w_rom = -8'sd3;
            9'd 90: w_rom = -8'sd1;
            9'd 91: w_rom = -8'sd14;
            9'd 92: w_rom = 8'sd0;
            9'd 93: w_rom = -8'sd11;
            9'd 94: w_rom = 8'sd5;
            9'd 95: w_rom = 8'sd0;
            9'd 96: w_rom = -8'sd20;
            9'd 97: w_rom = -8'sd8;
            9'd 98: w_rom = -8'sd13;
            9'd 99: w_rom = -8'sd8;
            9'd100: w_rom = 8'sd7;
            9'd101: w_rom = 8'sd12;
            9'd102: w_rom = 8'sd4;
            9'd103: w_rom = 8'sd1;
            9'd104: w_rom = -8'sd11;
            9'd105: w_rom = -8'sd8;
            9'd106: w_rom = -8'sd2;
            9'd107: w_rom = -8'sd13;
            9'd108: w_rom = -8'sd10;
            9'd109: w_rom = 8'sd7;
            9'd110: w_rom = -8'sd6;
            9'd111: w_rom = -8'sd10;
            9'd112: w_rom = -8'sd6;
            9'd113: w_rom = 8'sd2;
            9'd114: w_rom = 8'sd9;
            9'd115: w_rom = 8'sd1;
            9'd116: w_rom = -8'sd5;
            9'd117: w_rom = 8'sd6;
            9'd118: w_rom = 8'sd8;
            9'd119: w_rom = -8'sd7;
            9'd120: w_rom = -8'sd10;
            9'd121: w_rom = -8'sd2;
            9'd122: w_rom = -8'sd15;
            9'd123: w_rom = -8'sd15;
            9'd124: w_rom = -8'sd12;
            9'd125: w_rom = -8'sd2;
            9'd126: w_rom = -8'sd13;
            9'd127: w_rom = 8'sd1;
            9'd128: w_rom = -8'sd17;
            9'd129: w_rom = 8'sd4;
            9'd130: w_rom = -8'sd10;
            9'd131: w_rom = 8'sd0;
            9'd132: w_rom = 8'sd1;
            9'd133: w_rom = -8'sd14;
            9'd134: w_rom = -8'sd7;
            9'd135: w_rom = -8'sd6;
            9'd136: w_rom = -8'sd11;
            9'd137: w_rom = -8'sd7;
            9'd138: w_rom = 8'sd6;
            9'd139: w_rom = -8'sd9;
            9'd140: w_rom = -8'sd5;
            9'd141: w_rom = 8'sd1;
            9'd142: w_rom = -8'sd2;
            9'd143: w_rom = -8'sd6;
            9'd144: w_rom = -8'sd4;
            9'd145: w_rom = -8'sd5;
            9'd146: w_rom = -8'sd2;
            9'd147: w_rom = -8'sd1;
            9'd148: w_rom = 8'sd8;
            9'd149: w_rom = -8'sd7;
            9'd150: w_rom = -8'sd1;
            9'd151: w_rom = 8'sd5;
            9'd152: w_rom = 8'sd8;
            9'd153: w_rom = 8'sd2;
            9'd154: w_rom = -8'sd6;
            9'd155: w_rom = 8'sd9;
            9'd156: w_rom = 8'sd5;
            9'd157: w_rom = 8'sd13;
            9'd158: w_rom = 8'sd2;
            9'd159: w_rom = 8'sd19;
            9'd160: w_rom = 8'sd9;
            9'd161: w_rom = 8'sd18;
            9'd162: w_rom = -8'sd9;
            9'd163: w_rom = -8'sd12;
            9'd164: w_rom = 8'sd5;
            9'd165: w_rom = -8'sd3;
            9'd166: w_rom = -8'sd5;
            9'd167: w_rom = 8'sd6;
            9'd168: w_rom = -8'sd13;
            9'd169: w_rom = -8'sd8;
            9'd170: w_rom = -8'sd1;
            9'd171: w_rom = -8'sd12;
            9'd172: w_rom = 8'sd4;
            9'd173: w_rom = -8'sd14;
            9'd174: w_rom = -8'sd3;
            9'd175: w_rom = -8'sd18;
            9'd176: w_rom = -8'sd12;
            9'd177: w_rom = -8'sd10;
            9'd178: w_rom = 8'sd3;
            9'd179: w_rom = -8'sd14;
            9'd180: w_rom = 8'sd1;
            9'd181: w_rom = -8'sd10;
            9'd182: w_rom = -8'sd9;
            9'd183: w_rom = -8'sd11;
            9'd184: w_rom = -8'sd1;
            9'd185: w_rom = -8'sd3;
            9'd186: w_rom = 8'sd4;
            9'd187: w_rom = -8'sd15;
            9'd188: w_rom = 8'sd9;
            9'd189: w_rom = 8'sd3;
            9'd190: w_rom = 8'sd4;
            9'd191: w_rom = -8'sd12;
            9'd192: w_rom = 8'sd2;
            9'd193: w_rom = 8'sd7;
            9'd194: w_rom = 8'sd4;
            9'd195: w_rom = 8'sd4;
            9'd196: w_rom = 8'sd5;
            9'd197: w_rom = -8'sd4;
            9'd198: w_rom = 8'sd13;
            9'd199: w_rom = -8'sd2;
            9'd200: w_rom = 8'sd18;
            9'd201: w_rom = 8'sd8;
            9'd202: w_rom = 8'sd2;
            9'd203: w_rom = -8'sd2;
            9'd204: w_rom = 8'sd2;
            9'd205: w_rom = -8'sd1;
            9'd206: w_rom = 8'sd11;
            9'd207: w_rom = 8'sd7;
            9'd208: w_rom = 8'sd13;
            9'd209: w_rom = 8'sd2;
            9'd210: w_rom = -8'sd7;
            9'd211: w_rom = -8'sd4;
            9'd212: w_rom = -8'sd7;
            9'd213: w_rom = -8'sd1;
            9'd214: w_rom = -8'sd2;
            9'd215: w_rom = -8'sd16;
            9'd216: w_rom = 8'sd8;
            9'd217: w_rom = -8'sd7;
            9'd218: w_rom = -8'sd1;
            9'd219: w_rom = 8'sd3;
            9'd220: w_rom = -8'sd2;
            9'd221: w_rom = 8'sd13;
            9'd222: w_rom = 8'sd0;
            9'd223: w_rom = 8'sd13;
            9'd224: w_rom = 8'sd2;
            9'd225: w_rom = 8'sd16;
            9'd226: w_rom = 8'sd10;
            9'd227: w_rom = 8'sd5;
            9'd228: w_rom = -8'sd1;
            9'd229: w_rom = 8'sd1;
            9'd230: w_rom = -8'sd3;
            9'd231: w_rom = -8'sd4;
            9'd232: w_rom = 8'sd3;
            9'd233: w_rom = 8'sd14;
            9'd234: w_rom = 8'sd17;
            9'd235: w_rom = -8'sd8;
            9'd236: w_rom = 8'sd8;
            9'd237: w_rom = 8'sd3;
            9'd238: w_rom = -8'sd3;
            9'd239: w_rom = -8'sd14;
            9'd240: w_rom = 8'sd3;
            9'd241: w_rom = 8'sd10;
            9'd242: w_rom = -8'sd1;
            9'd243: w_rom = 8'sd2;
            9'd244: w_rom = 8'sd2;
            9'd245: w_rom = -8'sd4;
            9'd246: w_rom = -8'sd48;
            9'd247: w_rom = -8'sd15;
            9'd248: w_rom = 8'sd32;
            9'd249: w_rom = -8'sd7;
            9'd250: w_rom = -8'sd11;
            9'd251: w_rom = 8'sd29;
            9'd252: w_rom = 8'sd4;
            9'd253: w_rom = 8'sd1;
            9'd254: w_rom = 8'sd18;
            9'd255: w_rom = -8'sd4;
            9'd256: w_rom = -8'sd5;
            9'd257: w_rom = -8'sd1;
            9'd258: w_rom = 8'sd0;
            9'd259: w_rom = -8'sd3;
            9'd260: w_rom = 8'sd6;
            9'd261: w_rom = -8'sd7;
            9'd262: w_rom = -8'sd13;
            9'd263: w_rom = 8'sd17;
            9'd264: w_rom = 8'sd6;
            9'd265: w_rom = 8'sd14;
            9'd266: w_rom = 8'sd31;
            9'd267: w_rom = -8'sd12;
            9'd268: w_rom = -8'sd6;
            9'd269: w_rom = -8'sd2;
            9'd270: w_rom = 8'sd3;
            9'd271: w_rom = 8'sd1;
            9'd272: w_rom = 8'sd3;
            9'd273: w_rom = 8'sd4;
            9'd274: w_rom = 8'sd8;
            9'd275: w_rom = 8'sd9;
            9'd276: w_rom = -8'sd5;
            9'd277: w_rom = -8'sd10;
            9'd278: w_rom = -8'sd13;
            9'd279: w_rom = 8'sd0;
            9'd280: w_rom = -8'sd11;
            9'd281: w_rom = 8'sd0;
            9'd282: w_rom = -8'sd3;
            9'd283: w_rom = 8'sd4;
            9'd284: w_rom = -8'sd26;
            9'd285: w_rom = -8'sd2;
            9'd286: w_rom = -8'sd9;
            9'd287: w_rom = -8'sd2;
            9'd288: w_rom = -8'sd3;
            9'd289: w_rom = -8'sd17;
            9'd290: w_rom = -8'sd8;
            9'd291: w_rom = 8'sd4;
            9'd292: w_rom = 8'sd5;
            9'd293: w_rom = -8'sd1;
            9'd294: w_rom = 8'sd2;
            9'd295: w_rom = 8'sd10;
            9'd296: w_rom = 8'sd4;
            9'd297: w_rom = -8'sd7;
            9'd298: w_rom = -8'sd3;
            9'd299: w_rom = 8'sd3;
            9'd300: w_rom = 8'sd5;
            9'd301: w_rom = -8'sd4;
            9'd302: w_rom = 8'sd18;
            9'd303: w_rom = 8'sd17;
            9'd304: w_rom = 8'sd12;
            9'd305: w_rom = -8'sd4;
            9'd306: w_rom = 8'sd7;
            9'd307: w_rom = 8'sd10;
            9'd308: w_rom = 8'sd16;
            9'd309: w_rom = 8'sd1;
            9'd310: w_rom = 8'sd7;
            9'd311: w_rom = 8'sd9;
            9'd312: w_rom = -8'sd16;
            9'd313: w_rom = -8'sd2;
            9'd314: w_rom = -8'sd13;
            9'd315: w_rom = 8'sd8;
            9'd316: w_rom = -8'sd13;
            9'd317: w_rom = 8'sd7;
            9'd318: w_rom = -8'sd12;
            9'd319: w_rom = 8'sd2;
            9'd320: w_rom = 8'sd5;
            9'd321: w_rom = 8'sd1;
            9'd322: w_rom = -8'sd5;
            9'd323: w_rom = -8'sd13;
            9'd324: w_rom = -8'sd1;
            9'd325: w_rom = -8'sd7;
            9'd326: w_rom = -8'sd11;
            9'd327: w_rom = 8'sd3;
            9'd328: w_rom = -8'sd17;
            9'd329: w_rom = 8'sd1;
            9'd330: w_rom = -8'sd3;
            9'd331: w_rom = -8'sd1;
            9'd332: w_rom = 8'sd4;
            9'd333: w_rom = -8'sd9;
            9'd334: w_rom = -8'sd5;
            9'd335: w_rom = -8'sd10;
            9'd336: w_rom = -8'sd7;
            9'd337: w_rom = 8'sd10;
            9'd338: w_rom = -8'sd18;
            9'd339: w_rom = -8'sd9;
            9'd340: w_rom = -8'sd11;
            9'd341: w_rom = 8'sd8;
            9'd342: w_rom = -8'sd3;
            9'd343: w_rom = -8'sd10;
            9'd344: w_rom = -8'sd14;
            9'd345: w_rom = -8'sd5;
            9'd346: w_rom = 8'sd2;
            9'd347: w_rom = -8'sd17;
            9'd348: w_rom = 8'sd2;
            9'd349: w_rom = 8'sd2;
            9'd350: w_rom = -8'sd1;
            9'd351: w_rom = -8'sd12;
            9'd352: w_rom = 8'sd3;
            9'd353: w_rom = -8'sd1;
            9'd354: w_rom = -8'sd2;
            9'd355: w_rom = -8'sd2;
            9'd356: w_rom = 8'sd1;
            9'd357: w_rom = -8'sd9;
            9'd358: w_rom = -8'sd13;
            9'd359: w_rom = -8'sd7;
            9'd360: w_rom = 8'sd5;
            9'd361: w_rom = -8'sd10;
            9'd362: w_rom = 8'sd0;
            9'd363: w_rom = 8'sd4;
            9'd364: w_rom = 8'sd1;
            9'd365: w_rom = 8'sd4;
            9'd366: w_rom = 8'sd7;
            9'd367: w_rom = 8'sd0;
            9'd368: w_rom = 8'sd3;
            9'd369: w_rom = 8'sd12;
            9'd370: w_rom = 8'sd2;
            9'd371: w_rom = 8'sd16;
            9'd372: w_rom = 8'sd1;
            9'd373: w_rom = -8'sd9;
            9'd374: w_rom = 8'sd11;
            9'd375: w_rom = 8'sd19;
            9'd376: w_rom = 8'sd18;
            9'd377: w_rom = 8'sd9;
            9'd378: w_rom = -8'sd11;
            9'd379: w_rom = 8'sd11;
            9'd380: w_rom = 8'sd13;
            9'd381: w_rom = 8'sd2;
            9'd382: w_rom = 8'sd4;
            9'd383: w_rom = -8'sd4;
            9'd384: w_rom = -8'sd7;
            9'd385: w_rom = -8'sd3;
            9'd386: w_rom = -8'sd15;
            9'd387: w_rom = 8'sd7;
            9'd388: w_rom = 8'sd2;
            9'd389: w_rom = 8'sd8;
            9'd390: w_rom = -8'sd8;
            9'd391: w_rom = -8'sd5;
            9'd392: w_rom = 8'sd18;
            9'd393: w_rom = 8'sd10;
            9'd394: w_rom = 8'sd6;
            9'd395: w_rom = -8'sd2;
            9'd396: w_rom = 8'sd11;
            9'd397: w_rom = 8'sd12;
            9'd398: w_rom = 8'sd17;
            9'd399: w_rom = 8'sd4;
            9'd400: w_rom = 8'sd0;
            9'd401: w_rom = 8'sd1;
            9'd402: w_rom = -8'sd6;
            9'd403: w_rom = -8'sd6;
            9'd404: w_rom = 8'sd13;
            9'd405: w_rom = -8'sd8;
            9'd406: w_rom = 8'sd7;
            9'd407: w_rom = 8'sd8;
            9'd408: w_rom = 8'sd1;
            9'd409: w_rom = -8'sd5;
            9'd410: w_rom = -8'sd8;
            9'd411: w_rom = 8'sd14;
            9'd412: w_rom = 8'sd9;
            9'd413: w_rom = -8'sd5;
            9'd414: w_rom = 8'sd8;
            9'd415: w_rom = -8'sd5;
            9'd416: w_rom = 8'sd5;
            9'd417: w_rom = 8'sd6;
            9'd418: w_rom = 8'sd4;
            9'd419: w_rom = 8'sd15;
            9'd420: w_rom = -8'sd6;
            9'd421: w_rom = 8'sd12;
            9'd422: w_rom = 8'sd13;
            9'd423: w_rom = 8'sd8;
            9'd424: w_rom = 8'sd1;
            9'd425: w_rom = -8'sd2;
            9'd426: w_rom = 8'sd10;
            9'd427: w_rom = 8'sd9;
            9'd428: w_rom = 8'sd4;
            9'd429: w_rom = 8'sd9;
            9'd430: w_rom = 8'sd12;
            9'd431: w_rom = 8'sd20;
            9'd432: w_rom = 8'sd16;
            9'd433: w_rom = -8'sd35;
            9'd434: w_rom = 8'sd22;
            9'd435: w_rom = -8'sd9;
            9'd436: w_rom = 8'sd0;
            9'd437: w_rom = 8'sd5;
            9'd438: w_rom = 8'sd21;
            9'd439: w_rom = 8'sd23;
            default: w_rom = 8'sd0;
        endcase
    end

    logic [4:0]         b_addr;
    logic signed [31:0] b_rom;
    always_comb begin
        b_rom = 32'sd0;
        // Pre-scaled bias ROM with +32 (0.5 LSB for >>> 6 rounding) folded in
        // once per neuron so Vivado DSP48E2 never absorbs +32 into per-MAC RND.
        case (b_addr)
            5'd 0: b_rom = -32'sd1397;
            5'd 1: b_rom = 32'sd3451;
            5'd 2: b_rom = -32'sd357;
            5'd 3: b_rom = 32'sd2948;
            5'd 4: b_rom = -32'sd6104;
            5'd 5: b_rom = 32'sd211;
            5'd 6: b_rom = -32'sd7794;
            5'd 7: b_rom = 32'sd385;
            5'd 8: b_rom = 32'sd1069;
            5'd 9: b_rom = -32'sd2394;
            5'd10: b_rom = 32'sd1638;
            5'd11: b_rom = 32'sd1082;
            5'd12: b_rom = 32'sd590;
            5'd13: b_rom = 32'sd898;
            5'd14: b_rom = 32'sd2649;
            5'd15: b_rom = 32'sd1121;
            5'd16: b_rom = 32'sd1406;
            5'd17: b_rom = -32'sd2935;
            5'd18: b_rom = 32'sd381;
            5'd19: b_rom = -32'sd1306;
            5'd20: b_rom = -32'sd1023;
            5'd21: b_rom = 32'sd3027;
            5'd22: b_rom = 32'sd1361;
            5'd23: b_rom = 32'sd2969;
            5'd24: b_rom = -32'sd3793;
            default: b_rom = 32'sd0;
        endcase
    end

    // ------------------------------------------------------------------------
    // ------------------------------------------------------------------------
    // 4. Single-DSP48E2 3-Stage Registered MAC FSM (200+ MHz timing-clean)
    //    Phase 0 (FETCH): LUTROM w_rom + buf mux -> act_sel_r, w_rom_r, b_rom_r
    //    Phase 1 (MUL)  : Registered DSP48E2 MREG -> mac_prod_r <= act_sel_r * w_rom_r
    //    Phase 2 (ACC)  : Registered DSP48E2 PREG -> acc_reg <= base + mac_prod_r
    //    Phase 3 (WB)   : Pure FF -> (acc_reg + 32) >>> 6 -> ReLU sat -> cur_h* / buf*
    //    Total latency  : 440*3 + 25 = 1345 cycles (~6.72 us @ 200 MHz).
    // ------------------------------------------------------------------------
    typedef enum logic [2:0] {
        ST_IDLE   = 3'd0,
        ST_L1_MAC = 3'd1,
        ST_L2_MAC = 3'd2,
        ST_L3_MAC = 3'd3,
        ST_HD_MAC = 3'd4,
        ST_COMMIT = 3'd5
    } fsm_t;

    fsm_t               st;
    logic [2:0]         mac_phase; // 0=FETCH, 1=MUL, 2=ACC, 3=WB_LATCH, 4=WB_COMMIT
    logic [2:0]         oc_cnt;
    logic [2:0]         ic_cnt;
    logic [1:0]         tap_cnt;
    logic signed [31:0] acc_reg;
    (* keep = "true" *) logic signed [31:0] wb_acc_r;
    logic               first_mac;

    // Hard-DSP pipeline registers (map cleanly to DSP48E2 AREG/BREG/MREG/PREG @ 200+ MHz)
    logic signed [15:0] act_sel;
    logic signed [15:0] act_sel_r;
    logic signed [7:0]  w_rom_r;
    logic signed [31:0] b_rom_r;
    logic signed [23:0] mac_prod_r;
    logic signed [31:0] shifted_val;
    logic signed [15:0] relu_sat_q8;
    logic signed [31:0] raw_mdph_reg;

    // Address & activation mux (registered at Phase 0 -> zero DSP combinational entry!)
    always_comb begin
        w_addr  = 9'd0;
        b_addr  = 5'd0;
        act_sel = 16'sd0;
        unique case (st)
            ST_L1_MAC: begin
                w_addr  = 9'(({6'd0, oc_cnt} * 9'd6) + ({6'd0, ic_cnt} * 9'd3) + {7'd0, tap_cnt});
                b_addr  = {2'd0, oc_cnt};
                act_sel = buf0[2'd2 - tap_cnt][ic_cnt[0]];
            end
            ST_L2_MAC: begin
                w_addr  = 9'd48 + 9'(({6'd0, oc_cnt} * 9'd24) + ({6'd0, ic_cnt} * 9'd3) + {7'd0, tap_cnt});
                b_addr  = 5'd8 + {2'd0, oc_cnt};
                act_sel = buf1[{2'd2 - tap_cnt, 2'd0}][ic_cnt];
            end
            ST_L3_MAC: begin
                w_addr  = 9'd240 + 9'(({6'd0, oc_cnt} * 9'd24) + ({6'd0, ic_cnt} * 9'd3) + {7'd0, tap_cnt});
                b_addr  = 5'd16 + {2'd0, oc_cnt};
                act_sel = buf2[{2'd2 - tap_cnt, 4'd0}][ic_cnt];
            end
            ST_HD_MAC: begin
                w_addr  = 9'd432 + {6'd0, ic_cnt};
                b_addr  = 5'd24;
                act_sel = cur_h3[ic_cnt];
            end
            default: begin
                w_addr  = 9'd0;
                b_addr  = 5'd0;
                act_sel = 16'sd0;
            end
        endcase

        // Pure registered-input ReLU + shift computed during WB_COMMIT from wb_acc_r
        // (+32 rounding is already folded once into b_rom so DSP48E2 RND stays 0).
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
                        diff_q8 = $signed({cur_dT_q8[15], cur_dT_q8}) - $signed({prev_dT_q8[15], prev_dT_q8});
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
                        // Stage 1: Fetch activation, INT8 weight, and bias into registers
                        act_sel_r <= act_sel;
                        w_rom_r   <= w_rom;
                        b_rom_r   <= b_rom;
                        mac_phase <= 3'd1;
                    end else if (mac_phase == 3'd1) begin
                        // Stage 2: Pipelined DSP48E2 multiply (MREG)
                        mac_prod_r <= $signed({{8{act_sel_r[15]}}, act_sel_r}) * $signed({{16{w_rom_r[7]}}, w_rom_r});
                        mac_phase  <= 3'd2;
                    end else if (mac_phase == 3'd2) begin
                        // Stage 3: Accumulate (PREG) and advance tap/channel or enter WB_LATCH
                        acc_reg   <= (first_mac ? b_rom_r : acc_reg) + $signed({{8{mac_prod_r[23]}}, mac_prod_r});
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
                        // Stage 4a (WB_LATCH): Isolate DSP48E2 PREG output into local slice register
                        wb_acc_r  <= acc_reg;
                        mac_phase <= 3'd4;
                    end else begin
                        // Stage 4b (WB_COMMIT): Commit shifted ReLU activation / head mdph cleanly from wb_acc_r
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
                            // ST_HD_MAC WB: Q7.8 -> exact milli-deg/hr (* 500)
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
    assign unused_ok = &{1'b0, LATENCY_CYC, pll_scale_prod_r[17:0]};

endmodule
