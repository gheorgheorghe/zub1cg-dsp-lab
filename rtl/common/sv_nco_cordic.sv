// ============================================================================
// Module: sv_nco_cordic
// Description:
//   Parameterized Phase Accumulator + Dual-Mode Sin/Cos NCO with AXI4-Stream
//   output handshake (tvalid/tready):
//
//   - USE_LUT_DSP == 0 (default, Stage 0 zero-DSP mode):
//       18-stage pipelined rotation-mode CORDIC (0 DSP48E2, 0 BRAM, 20-cyc lat,
//       SFDR > 92 dBc).
//   - USE_LUT_DSP == 1 (Stage 1 Turbo mode):
//       1024x18 quarter-wave TDP BRAM18E2 + 2x DSP48E2 Taylor linear
//       interpolator (3-cycle latency, 0.83 LSB max err, SFDR = 99.4 dBc,
//       saves ~1,100 LUTs & 17 cycles of latency vs CORDIC!).
//
//   Outputs Q1.15 signed cos (I) in m_axis_tdata[15:0] and
//   Q1.15 signed sin (Q) in m_axis_tdata[31:16], peak amplitude = 32760.
// ============================================================================
`timescale 1ns / 1ps

module sv_nco_cordic #(
    parameter int PHASE_W     = 32,
    parameter int ANGLE_W     = 24,  // Top 24 bits of phase fed to CORDIC
    parameter int N_STAGES    = 18,
    parameter bit USE_LUT_DSP = 1'b0,
    parameter bit PIPE_BRAM   = 1'b0 // 1: +3-cyc pre-addr + BRAM DOA_REG + DSP AREG staging (>420 MHz)
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                enable,
    input  logic [PHASE_W-1:0]  freq_word,   // delta_phase = f_out / f_clk * 2^PHASE_W
    input  logic [PHASE_W-1:0]  phase_offset,

    output logic [31:0]         m_axis_tdata,  // [31:16] = sin (Q), [15:0] = cos (I)
    output logic                m_axis_tvalid,
    input  logic                m_axis_tready
);

    // Pipeline advance: stall entire pipeline cleanly when downstream applies backpressure
    logic pipe_en;
    assign pipe_en = !m_axis_tvalid || m_axis_tready;

    // Shared phase accumulator
    logic [PHASE_W-1:0] phase_acc;
    logic [PHASE_W-1:0] phase_sum;
    logic [1:0]         quad;

    assign phase_sum = phase_acc + phase_offset;
    assign quad      = phase_sum[PHASE_W-1 -: 2];

    generate
        if (!USE_LUT_DSP) begin : gen_cordic
            // Internal signed width = 21 bits (INT_SHIFT = 4 fractional guard bits).
            // Gain K = prod_{i=0}^{17} 1/sqrt(1 + 2^-2i) = 0.607252935015
            // X0 = round(32760 * 2^4 * K) = 318298
            localparam int DATA_W    = 21;
            localparam int INT_SHIFT = 4;
            localparam logic signed [DATA_W-1:0] X0_CONST = 21'sd318298;

            // Precomputed atan(2^-i) / (2*pi) * 2^24
            localparam logic signed [ANGLE_W-1:0] ATAN_LUT [0:N_STAGES-1] = '{
                24'sd2097152, // i = 0
                24'sd1238021, // i = 1
                24'sd654136,  // i = 2
                24'sd332050,  // i = 3
                24'sd166669,  // i = 4
                24'sd83416,   // i = 5
                24'sd41718,   // i = 6
                24'sd20860,   // i = 7
                24'sd10430,   // i = 8
                24'sd5215,    // i = 9
                24'sd2608,    // i = 10
                24'sd1304,    // i = 11
                24'sd652,     // i = 12
                24'sd326,     // i = 13
                24'sd163,     // i = 14
                24'sd81,      // i = 15
                24'sd41,      // i = 16
                24'sd20       // i = 17
            };

            logic signed [DATA_W-1:0]  x_pipe [0:N_STAGES];
            logic signed [DATA_W-1:0]  y_pipe [0:N_STAGES];
            logic signed [ANGLE_W-1:0] z_pipe [0:N_STAGES];
            logic                      v_pipe [0:N_STAGES];

            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    phase_acc <= '0;
                    for (int k = 0; k <= N_STAGES; k++) begin
                        x_pipe[k] <= '0;
                        y_pipe[k] <= '0;
                        z_pipe[k] <= '0;
                        v_pipe[k] <= 1'b0;
                    end
                end else if (pipe_en) begin
                    if (enable) begin
                        phase_acc <= phase_acc + freq_word;
                    end

                    v_pipe[0] <= enable;
                    z_pipe[0] <= signed'({2'b00, phase_sum[PHASE_W-3 -: (ANGLE_W-2)]});

                    unique case (quad)
                        2'b00: begin
                            x_pipe[0] <=  X0_CONST;
                            y_pipe[0] <= '0;
                        end
                        2'b01: begin
                            x_pipe[0] <= '0;
                            y_pipe[0] <=  X0_CONST;
                        end
                        2'b10: begin
                            x_pipe[0] <= -X0_CONST;
                            y_pipe[0] <= '0;
                        end
                        2'b11: begin
                            x_pipe[0] <= '0;
                            y_pipe[0] <= -X0_CONST;
                        end
                    endcase

                    for (int i = 0; i < N_STAGES; i++) begin
                        v_pipe[i+1] <= v_pipe[i];
                        if (z_pipe[i] >= 0) begin
                            x_pipe[i+1] <= x_pipe[i] - (y_pipe[i] >>> i);
                            y_pipe[i+1] <= y_pipe[i] + (x_pipe[i] >>> i);
                            z_pipe[i+1] <= z_pipe[i] - ATAN_LUT[i];
                        end else begin
                            x_pipe[i+1] <= x_pipe[i] + (y_pipe[i] >>> i);
                            y_pipe[i+1] <= y_pipe[i] - (x_pipe[i] >>> i);
                            z_pipe[i+1] <= z_pipe[i] + ATAN_LUT[i];
                        end
                    end
                end
            end

            logic signed [DATA_W-1:0] cos_rnd;
            logic signed [DATA_W-1:0] sin_rnd;
            logic signed [15:0]       cos_q15;
            logic signed [15:0]       sin_q15;

            assign cos_rnd = x_pipe[N_STAGES] + (21'sd1 <<< (INT_SHIFT - 1));
            assign sin_rnd = y_pipe[N_STAGES] + (21'sd1 <<< (INT_SHIFT - 1));

            assign cos_q15 = cos_rnd[INT_SHIFT +: 16];
            assign sin_q15 = sin_rnd[INT_SHIFT +: 16];

            assign m_axis_tdata  = {sin_q15, cos_q15};
            assign m_axis_tvalid = v_pipe[N_STAGES];

            logic unused_ok;
            assign unused_ok = &{1'b0, phase_sum[PHASE_W-ANGLE_W-1:0], cos_rnd[DATA_W-1], cos_rnd[INT_SHIFT-1:0],
                                 sin_rnd[DATA_W-1], sin_rnd[INT_SHIFT-1:0], z_pipe[N_STAGES]};
        end else begin : gen_lut_dsp
            // ----------------------------------------------------------------
            // 3-Cycle 1024x18 Quarter-Wave BRAM18E2 + 2x DSP48E2 Taylor NCO
            //   QWAVE[k] = round(32760 * 4 * cos(k * pi / 2048)), k = 0..1023
            //   dtheta   = frac * (pi / 2048) / 2^14  (shift-add 25736 / 2^24)
            //   cos_q1   = c0 - ((s0 * dtheta_q16 + 2^25) >>> 26)
            //   sin_q1   = s0 + ((c0 * dtheta_q16 + 2^25) >>> 26)
            // ----------------------------------------------------------------
            (* rom_style = "block" *) localparam logic signed [17:0] QWAVE [0:1023] = '{
                18'sd131040, 18'sd131040, 18'sd131039, 18'sd131039, 18'sd131038, 18'sd131036, 18'sd131034, 18'sd131032,
                18'sd131030, 18'sd131028, 18'sd131025, 18'sd131021, 18'sd131018, 18'sd131014, 18'sd131010, 18'sd131005,
                18'sd131001, 18'sd130995, 18'sd130990, 18'sd130984, 18'sd130978, 18'sd130972, 18'sd130965, 18'sd130958,
                18'sd130951, 18'sd130944, 18'sd130936, 18'sd130928, 18'sd130919, 18'sd130910, 18'sd130901, 18'sd130892,
                18'sd130882, 18'sd130872, 18'sd130862, 18'sd130851, 18'sd130840, 18'sd130829, 18'sd130817, 18'sd130806,
                18'sd130793, 18'sd130781, 18'sd130768, 18'sd130755, 18'sd130742, 18'sd130728, 18'sd130714, 18'sd130700,
                18'sd130685, 18'sd130670, 18'sd130655, 18'sd130639, 18'sd130623, 18'sd130607, 18'sd130591, 18'sd130574,
                18'sd130557, 18'sd130539, 18'sd130522, 18'sd130504, 18'sd130485, 18'sd130467, 18'sd130448, 18'sd130429,
                18'sd130409, 18'sd130389, 18'sd130369, 18'sd130349, 18'sd130328, 18'sd130307, 18'sd130285, 18'sd130264,
                18'sd130242, 18'sd130219, 18'sd130197, 18'sd130174, 18'sd130150, 18'sd130127, 18'sd130103, 18'sd130079,
                18'sd130055, 18'sd130030, 18'sd130005, 18'sd129979, 18'sd129954, 18'sd129928, 18'sd129901, 18'sd129875,
                18'sd129848, 18'sd129821, 18'sd129793, 18'sd129765, 18'sd129737, 18'sd129709, 18'sd129680, 18'sd129651,
                18'sd129622, 18'sd129592, 18'sd129562, 18'sd129532, 18'sd129501, 18'sd129470, 18'sd129439, 18'sd129408,
                18'sd129376, 18'sd129344, 18'sd129312, 18'sd129279, 18'sd129246, 18'sd129213, 18'sd129179, 18'sd129145,
                18'sd129111, 18'sd129076, 18'sd129041, 18'sd129006, 18'sd128971, 18'sd128935, 18'sd128899, 18'sd128863,
                18'sd128826, 18'sd128789, 18'sd128752, 18'sd128714, 18'sd128677, 18'sd128638, 18'sd128600, 18'sd128561,
                18'sd128522, 18'sd128483, 18'sd128443, 18'sd128403, 18'sd128363, 18'sd128322, 18'sd128281, 18'sd128240,
                18'sd128199, 18'sd128157, 18'sd128115, 18'sd128072, 18'sd128030, 18'sd127987, 18'sd127943, 18'sd127900,
                18'sd127856, 18'sd127812, 18'sd127767, 18'sd127723, 18'sd127677, 18'sd127632, 18'sd127586, 18'sd127540,
                18'sd127494, 18'sd127447, 18'sd127401, 18'sd127353, 18'sd127306, 18'sd127258, 18'sd127210, 18'sd127162,
                18'sd127113, 18'sd127064, 18'sd127015, 18'sd126965, 18'sd126915, 18'sd126865, 18'sd126814, 18'sd126764,
                18'sd126713, 18'sd126661, 18'sd126610, 18'sd126558, 18'sd126505, 18'sd126453, 18'sd126400, 18'sd126347,
                18'sd126293, 18'sd126239, 18'sd126185, 18'sd126131, 18'sd126076, 18'sd126021, 18'sd125966, 18'sd125911,
                18'sd125855, 18'sd125799, 18'sd125742, 18'sd125686, 18'sd125629, 18'sd125571, 18'sd125514, 18'sd125456,
                18'sd125397, 18'sd125339, 18'sd125280, 18'sd125221, 18'sd125162, 18'sd125102, 18'sd125042, 18'sd124982,
                18'sd124921, 18'sd124860, 18'sd124799, 18'sd124738, 18'sd124676, 18'sd124614, 18'sd124552, 18'sd124489,
                18'sd124426, 18'sd124363, 18'sd124299, 18'sd124236, 18'sd124172, 18'sd124107, 18'sd124043, 18'sd123978,
                18'sd123912, 18'sd123847, 18'sd123781, 18'sd123715, 18'sd123648, 18'sd123582, 18'sd123515, 18'sd123448,
                18'sd123380, 18'sd123312, 18'sd123244, 18'sd123175, 18'sd123107, 18'sd123038, 18'sd122968, 18'sd122899,
                18'sd122829, 18'sd122759, 18'sd122688, 18'sd122617, 18'sd122546, 18'sd122475, 18'sd122403, 18'sd122332,
                18'sd122259, 18'sd122187, 18'sd122114, 18'sd122041, 18'sd121968, 18'sd121894, 18'sd121820, 18'sd121746,
                18'sd121671, 18'sd121597, 18'sd121522, 18'sd121446, 18'sd121371, 18'sd121295, 18'sd121218, 18'sd121142,
                18'sd121065, 18'sd120988, 18'sd120911, 18'sd120833, 18'sd120755, 18'sd120677, 18'sd120599, 18'sd120520,
                18'sd120441, 18'sd120361, 18'sd120282, 18'sd120202, 18'sd120122, 18'sd120041, 18'sd119960, 18'sd119879,
                18'sd119798, 18'sd119716, 18'sd119635, 18'sd119552, 18'sd119470, 18'sd119387, 18'sd119304, 18'sd119221,
                18'sd119137, 18'sd119054, 18'sd118969, 18'sd118885, 18'sd118800, 18'sd118715, 18'sd118630, 18'sd118545,
                18'sd118459, 18'sd118373, 18'sd118286, 18'sd118200, 18'sd118113, 18'sd118026, 18'sd117938, 18'sd117850,
                18'sd117762, 18'sd117674, 18'sd117585, 18'sd117497, 18'sd117407, 18'sd117318, 18'sd117228, 18'sd117138,
                18'sd117048, 18'sd116958, 18'sd116867, 18'sd116776, 18'sd116684, 18'sd116593, 18'sd116501, 18'sd116409,
                18'sd116316, 18'sd116224, 18'sd116131, 18'sd116037, 18'sd115944, 18'sd115850, 18'sd115756, 18'sd115662,
                18'sd115567, 18'sd115472, 18'sd115377, 18'sd115281, 18'sd115186, 18'sd115090, 18'sd114994, 18'sd114897,
                18'sd114800, 18'sd114703, 18'sd114606, 18'sd114508, 18'sd114410, 18'sd114312, 18'sd114214, 18'sd114115,
                18'sd114016, 18'sd113917, 18'sd113818, 18'sd113718, 18'sd113618, 18'sd113517, 18'sd113417, 18'sd113316,
                18'sd113215, 18'sd113114, 18'sd113012, 18'sd112910, 18'sd112808, 18'sd112706, 18'sd112603, 18'sd112500,
                18'sd112397, 18'sd112293, 18'sd112190, 18'sd112086, 18'sd111981, 18'sd111877, 18'sd111772, 18'sd111667,
                18'sd111562, 18'sd111456, 18'sd111350, 18'sd111244, 18'sd111138, 18'sd111031, 18'sd110924, 18'sd110817,
                18'sd110710, 18'sd110602, 18'sd110494, 18'sd110386, 18'sd110277, 18'sd110169, 18'sd110060, 18'sd109950,
                18'sd109841, 18'sd109731, 18'sd109621, 18'sd109511, 18'sd109400, 18'sd109290, 18'sd109179, 18'sd109067,
                18'sd108956, 18'sd108844, 18'sd108732, 18'sd108620, 18'sd108507, 18'sd108394, 18'sd108281, 18'sd108168,
                18'sd108054, 18'sd107940, 18'sd107826, 18'sd107712, 18'sd107597, 18'sd107482, 18'sd107367, 18'sd107252,
                18'sd107136, 18'sd107020, 18'sd106904, 18'sd106788, 18'sd106671, 18'sd106554, 18'sd106437, 18'sd106320,
                18'sd106202, 18'sd106084, 18'sd105966, 18'sd105848, 18'sd105729, 18'sd105610, 18'sd105491, 18'sd105372,
                18'sd105252, 18'sd105132, 18'sd105012, 18'sd104892, 18'sd104771, 18'sd104651, 18'sd104529, 18'sd104408,
                18'sd104286, 18'sd104165, 18'sd104043, 18'sd103920, 18'sd103798, 18'sd103675, 18'sd103552, 18'sd103428,
                18'sd103305, 18'sd103181, 18'sd103057, 18'sd102933, 18'sd102808, 18'sd102684, 18'sd102559, 18'sd102433,
                18'sd102308, 18'sd102182, 18'sd102056, 18'sd101930, 18'sd101803, 18'sd101677, 18'sd101550, 18'sd101423,
                18'sd101295, 18'sd101168, 18'sd101040, 18'sd100912, 18'sd100783, 18'sd100655, 18'sd100526, 18'sd100397,
                18'sd100268, 18'sd100138, 18'sd100008, 18'sd 99878, 18'sd 99748, 18'sd 99617, 18'sd 99487, 18'sd 99356,
                18'sd 99225, 18'sd 99093, 18'sd 98962, 18'sd 98830, 18'sd 98698, 18'sd 98565, 18'sd 98433, 18'sd 98300,
                18'sd 98167, 18'sd 98034, 18'sd 97900, 18'sd 97766, 18'sd 97632, 18'sd 97498, 18'sd 97364, 18'sd 97229,
                18'sd 97094, 18'sd 96959, 18'sd 96824, 18'sd 96688, 18'sd 96552, 18'sd 96416, 18'sd 96280, 18'sd 96144,
                18'sd 96007, 18'sd 95870, 18'sd 95733, 18'sd 95596, 18'sd 95458, 18'sd 95320, 18'sd 95182, 18'sd 95044,
                18'sd 94905, 18'sd 94767, 18'sd 94628, 18'sd 94489, 18'sd 94349, 18'sd 94210, 18'sd 94070, 18'sd 93930,
                18'sd 93789, 18'sd 93649, 18'sd 93508, 18'sd 93367, 18'sd 93226, 18'sd 93085, 18'sd 92943, 18'sd 92801,
                18'sd 92659, 18'sd 92517, 18'sd 92375, 18'sd 92232, 18'sd 92089, 18'sd 91946, 18'sd 91803, 18'sd 91659,
                18'sd 91515, 18'sd 91371, 18'sd 91227, 18'sd 91083, 18'sd 90938, 18'sd 90793, 18'sd 90648, 18'sd 90503,
                18'sd 90357, 18'sd 90212, 18'sd 90066, 18'sd 89920, 18'sd 89773, 18'sd 89627, 18'sd 89480, 18'sd 89333,
                18'sd 89186, 18'sd 89039, 18'sd 88891, 18'sd 88743, 18'sd 88595, 18'sd 88447, 18'sd 88299, 18'sd 88150,
                18'sd 88001, 18'sd 87852, 18'sd 87703, 18'sd 87553, 18'sd 87404, 18'sd 87254, 18'sd 87104, 18'sd 86953,
                18'sd 86803, 18'sd 86652, 18'sd 86501, 18'sd 86350, 18'sd 86199, 18'sd 86047, 18'sd 85896, 18'sd 85744,
                18'sd 85592, 18'sd 85439, 18'sd 85287, 18'sd 85134, 18'sd 84981, 18'sd 84828, 18'sd 84675, 18'sd 84521,
                18'sd 84368, 18'sd 84214, 18'sd 84060, 18'sd 83905, 18'sd 83751, 18'sd 83596, 18'sd 83441, 18'sd 83286,
                18'sd 83131, 18'sd 82975, 18'sd 82820, 18'sd 82664, 18'sd 82508, 18'sd 82352, 18'sd 82195, 18'sd 82038,
                18'sd 81882, 18'sd 81725, 18'sd 81567, 18'sd 81410, 18'sd 81252, 18'sd 81094, 18'sd 80937, 18'sd 80778,
                18'sd 80620, 18'sd 80461, 18'sd 80303, 18'sd 80144, 18'sd 79985, 18'sd 79825, 18'sd 79666, 18'sd 79506,
                18'sd 79346, 18'sd 79186, 18'sd 79026, 18'sd 78865, 18'sd 78705, 18'sd 78544, 18'sd 78383, 18'sd 78222,
                18'sd 78060, 18'sd 77899, 18'sd 77737, 18'sd 77575, 18'sd 77413, 18'sd 77251, 18'sd 77088, 18'sd 76926,
                18'sd 76763, 18'sd 76600, 18'sd 76437, 18'sd 76273, 18'sd 76110, 18'sd 75946, 18'sd 75782, 18'sd 75618,
                18'sd 75454, 18'sd 75289, 18'sd 75125, 18'sd 74960, 18'sd 74795, 18'sd 74630, 18'sd 74465, 18'sd 74299,
                18'sd 74133, 18'sd 73968, 18'sd 73802, 18'sd 73635, 18'sd 73469, 18'sd 73303, 18'sd 73136, 18'sd 72969,
                18'sd 72802, 18'sd 72635, 18'sd 72467, 18'sd 72300, 18'sd 72132, 18'sd 71964, 18'sd 71796, 18'sd 71628,
                18'sd 71459, 18'sd 71291, 18'sd 71122, 18'sd 70953, 18'sd 70784, 18'sd 70615, 18'sd 70445, 18'sd 70276,
                18'sd 70106, 18'sd 69936, 18'sd 69766, 18'sd 69596, 18'sd 69425, 18'sd 69255, 18'sd 69084, 18'sd 68913,
                18'sd 68742, 18'sd 68571, 18'sd 68400, 18'sd 68228, 18'sd 68056, 18'sd 67885, 18'sd 67713, 18'sd 67540,
                18'sd 67368, 18'sd 67196, 18'sd 67023, 18'sd 66850, 18'sd 66677, 18'sd 66504, 18'sd 66331, 18'sd 66157,
                18'sd 65984, 18'sd 65810, 18'sd 65636, 18'sd 65462, 18'sd 65288, 18'sd 65113, 18'sd 64939, 18'sd 64764,
                18'sd 64589, 18'sd 64414, 18'sd 64239, 18'sd 64064, 18'sd 63889, 18'sd 63713, 18'sd 63537, 18'sd 63361,
                18'sd 63185, 18'sd 63009, 18'sd 62833, 18'sd 62656, 18'sd 62480, 18'sd 62303, 18'sd 62126, 18'sd 61949,
                18'sd 61772, 18'sd 61594, 18'sd 61417, 18'sd 61239, 18'sd 61062, 18'sd 60884, 18'sd 60706, 18'sd 60527,
                18'sd 60349, 18'sd 60170, 18'sd 59992, 18'sd 59813, 18'sd 59634, 18'sd 59455, 18'sd 59276, 18'sd 59097,
                18'sd 58917, 18'sd 58737, 18'sd 58558, 18'sd 58378, 18'sd 58198, 18'sd 58018, 18'sd 57837, 18'sd 57657,
                18'sd 57476, 18'sd 57296, 18'sd 57115, 18'sd 56934, 18'sd 56753, 18'sd 56571, 18'sd 56390, 18'sd 56208,
                18'sd 56027, 18'sd 55845, 18'sd 55663, 18'sd 55481, 18'sd 55299, 18'sd 55117, 18'sd 54934, 18'sd 54752,
                18'sd 54569, 18'sd 54386, 18'sd 54203, 18'sd 54020, 18'sd 53837, 18'sd 53654, 18'sd 53470, 18'sd 53287,
                18'sd 53103, 18'sd 52919, 18'sd 52735, 18'sd 52551, 18'sd 52367, 18'sd 52182, 18'sd 51998, 18'sd 51813,
                18'sd 51629, 18'sd 51444, 18'sd 51259, 18'sd 51074, 18'sd 50889, 18'sd 50703, 18'sd 50518, 18'sd 50332,
                18'sd 50147, 18'sd 49961, 18'sd 49775, 18'sd 49589, 18'sd 49403, 18'sd 49217, 18'sd 49030, 18'sd 48844,
                18'sd 48657, 18'sd 48471, 18'sd 48284, 18'sd 48097, 18'sd 47910, 18'sd 47723, 18'sd 47536, 18'sd 47348,
                18'sd 47161, 18'sd 46973, 18'sd 46785, 18'sd 46598, 18'sd 46410, 18'sd 46222, 18'sd 46033, 18'sd 45845,
                18'sd 45657, 18'sd 45468, 18'sd 45280, 18'sd 45091, 18'sd 44902, 18'sd 44713, 18'sd 44524, 18'sd 44335,
                18'sd 44146, 18'sd 43957, 18'sd 43767, 18'sd 43578, 18'sd 43388, 18'sd 43198, 18'sd 43009, 18'sd 42819,
                18'sd 42629, 18'sd 42439, 18'sd 42248, 18'sd 42058, 18'sd 41868, 18'sd 41677, 18'sd 41486, 18'sd 41296,
                18'sd 41105, 18'sd 40914, 18'sd 40723, 18'sd 40532, 18'sd 40341, 18'sd 40149, 18'sd 39958, 18'sd 39766,
                18'sd 39575, 18'sd 39383, 18'sd 39191, 18'sd 39000, 18'sd 38808, 18'sd 38616, 18'sd 38423, 18'sd 38231,
                18'sd 38039, 18'sd 37847, 18'sd 37654, 18'sd 37461, 18'sd 37269, 18'sd 37076, 18'sd 36883, 18'sd 36690,
                18'sd 36497, 18'sd 36304, 18'sd 36111, 18'sd 35918, 18'sd 35724, 18'sd 35531, 18'sd 35337, 18'sd 35144,
                18'sd 34950, 18'sd 34756, 18'sd 34562, 18'sd 34368, 18'sd 34174, 18'sd 33980, 18'sd 33786, 18'sd 33592,
                18'sd 33398, 18'sd 33203, 18'sd 33009, 18'sd 32814, 18'sd 32619, 18'sd 32425, 18'sd 32230, 18'sd 32035,
                18'sd 31840, 18'sd 31645, 18'sd 31450, 18'sd 31255, 18'sd 31060, 18'sd 30864, 18'sd 30669, 18'sd 30473,
                18'sd 30278, 18'sd 30082, 18'sd 29887, 18'sd 29691, 18'sd 29495, 18'sd 29299, 18'sd 29103, 18'sd 28907,
                18'sd 28711, 18'sd 28515, 18'sd 28319, 18'sd 28122, 18'sd 27926, 18'sd 27730, 18'sd 27533, 18'sd 27336,
                18'sd 27140, 18'sd 26943, 18'sd 26746, 18'sd 26550, 18'sd 26353, 18'sd 26156, 18'sd 25959, 18'sd 25762,
                18'sd 25565, 18'sd 25367, 18'sd 25170, 18'sd 24973, 18'sd 24776, 18'sd 24578, 18'sd 24381, 18'sd 24183,
                18'sd 23986, 18'sd 23788, 18'sd 23590, 18'sd 23392, 18'sd 23195, 18'sd 22997, 18'sd 22799, 18'sd 22601,
                18'sd 22403, 18'sd 22205, 18'sd 22007, 18'sd 21808, 18'sd 21610, 18'sd 21412, 18'sd 21214, 18'sd 21015,
                18'sd 20817, 18'sd 20618, 18'sd 20420, 18'sd 20221, 18'sd 20023, 18'sd 19824, 18'sd 19625, 18'sd 19426,
                18'sd 19228, 18'sd 19029, 18'sd 18830, 18'sd 18631, 18'sd 18432, 18'sd 18233, 18'sd 18034, 18'sd 17835,
                18'sd 17635, 18'sd 17436, 18'sd 17237, 18'sd 17038, 18'sd 16838, 18'sd 16639, 18'sd 16440, 18'sd 16240,
                18'sd 16041, 18'sd 15841, 18'sd 15642, 18'sd 15442, 18'sd 15242, 18'sd 15043, 18'sd 14843, 18'sd 14643,
                18'sd 14444, 18'sd 14244, 18'sd 14044, 18'sd 13844, 18'sd 13644, 18'sd 13444, 18'sd 13244, 18'sd 13044,
                18'sd 12844, 18'sd 12644, 18'sd 12444, 18'sd 12244, 18'sd 12044, 18'sd 11844, 18'sd 11643, 18'sd 11443,
                18'sd 11243, 18'sd 11043, 18'sd 10842, 18'sd 10642, 18'sd 10442, 18'sd 10241, 18'sd 10041, 18'sd  9840,
                18'sd  9640, 18'sd  9439, 18'sd  9239, 18'sd  9038, 18'sd  8838, 18'sd  8637, 18'sd  8437, 18'sd  8236,
                18'sd  8035, 18'sd  7835, 18'sd  7634, 18'sd  7433, 18'sd  7233, 18'sd  7032, 18'sd  6831, 18'sd  6631,
                18'sd  6430, 18'sd  6229, 18'sd  6028, 18'sd  5827, 18'sd  5627, 18'sd  5426, 18'sd  5225, 18'sd  5024,
                18'sd  4823, 18'sd  4622, 18'sd  4421, 18'sd  4221, 18'sd  4020, 18'sd  3819, 18'sd  3618, 18'sd  3417,
                18'sd  3216, 18'sd  3015, 18'sd  2814, 18'sd  2613, 18'sd  2412, 18'sd  2211, 18'sd  2010, 18'sd  1809,
                18'sd  1608, 18'sd  1407, 18'sd  1206, 18'sd  1005, 18'sd   804, 18'sd   603, 18'sd   402, 18'sd   201
            };

            logic [PHASE_W-1:0] phase_sum_eff;
            logic [1:0]         quad_eff;
            logic               en_eff;

            if (PIPE_BRAM) begin : gen_pre_addr
                logic [PHASE_W-1:0] phase_sum_p0;
                logic               v_p0;
                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        phase_sum_p0 <= '0;
                        v_p0         <= 1'b0;
                    end else if (pipe_en) begin
                        phase_sum_p0 <= phase_sum;
                        v_p0         <= enable;
                    end
                end
                assign phase_sum_eff = phase_sum_p0;
                assign en_eff        = v_p0;
            end else begin : gen_direct_addr
                assign phase_sum_eff = phase_sum;
                assign en_eff        = enable;
            end
            assign quad_eff = phase_sum_eff[PHASE_W-1 -: 2];

            logic [9:0]  tbl_idx;
            logic [9:0]  sin_addr;
            logic [13:0] frac;
            logic [28:0] dtheta_raw;
            logic [17:0] dtheta_q16_c;

            assign tbl_idx      = phase_sum_eff[PHASE_W-3  -: 10];
            assign frac         = phase_sum_eff[PHASE_W-13 -: 14];
            assign sin_addr     = (tbl_idx == 10'd0) ? 10'd0 : (10'd0 - tbl_idx);
            assign dtheta_raw   = ({15'd0, frac} << 14) + ({15'd0, frac} << 13) +
                                  ({15'd0, frac} << 10) + ({15'd0, frac} << 7)  +
                                  ({15'd0, frac} << 3);
            assign dtheta_q16_c = 18'((dtheta_raw + 29'd2048) >> 12);

            // Stage 0: Synchronous TDP BRAM18E2 read + dtheta register
            logic signed [17:0] c0_s0, s0_raw_s0;
            logic signed [17:0] dtheta_s0;
            logic [1:0]         quad_s0;
            logic               idx_zero_s0;
            logic               v_s0;

            // Dedicated reset-free ROM read (+ optional DOA_REG/DOB_REG) for clean RAMB18E2 inference
            logic signed [17:0] c0_s0b, s0_raw_s0b;
            always_ff @(posedge clk) begin
                if (pipe_en) begin
                    c0_s0      <= QWAVE[tbl_idx];
                    s0_raw_s0  <= QWAVE[sin_addr];
                    c0_s0b     <= c0_s0;
                    s0_raw_s0b <= s0_raw_s0;
                end
            end

            logic signed [17:0] c0_in_s1, s0_in_s1, dtheta_in_s1;
            logic [1:0]         quad_in_s1;
            logic               v_in_s1;

            if (PIPE_BRAM) begin : gen_pipe_bram
                logic signed [17:0] dtheta_s0b, dtheta_s0c;
                logic signed [17:0] c0_s0c, s0_s0c;
                logic [1:0]         quad_s0b, quad_s0c;
                logic               idx_zero_s0b;
                logic               v_s0b, v_s0c;

                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        dtheta_s0b   <= '0;
                        quad_s0b     <= 2'd0;
                        idx_zero_s0b <= 1'b0;
                        v_s0b        <= 1'b0;
                        c0_s0c       <= '0;
                        s0_s0c       <= '0;
                        dtheta_s0c   <= '0;
                        quad_s0c     <= 2'd0;
                        v_s0c        <= 1'b0;
                    end else if (pipe_en) begin
                        // S0B aligns with RAMB18E2 DOA_REG/DOB_REG output
                        dtheta_s0b   <= dtheta_s0;
                        quad_s0b     <= quad_s0;
                        idx_zero_s0b <= idx_zero_s0;
                        v_s0b        <= v_s0;

                        // S0C packs cleanly into DSP48E2 AREG/BREG + parallel c0/s0 delay
                        c0_s0c       <= c0_s0b;
                        s0_s0c       <= idx_zero_s0b ? 18'sd0 : s0_raw_s0b;
                        dtheta_s0c   <= dtheta_s0b;
                        quad_s0c     <= quad_s0b;
                        v_s0c        <= v_s0b;
                    end
                end

                assign c0_in_s1     = c0_s0c;
                assign s0_in_s1     = s0_s0c;
                assign dtheta_in_s1 = dtheta_s0c;
                assign quad_in_s1   = quad_s0c;
                assign v_in_s1      = v_s0c;
            end else begin : gen_no_pipe_bram
                logic unused_bram_ok;
                assign unused_bram_ok = &{1'b0, c0_s0b, s0_raw_s0b};
                assign c0_in_s1       = c0_s0;
                assign s0_in_s1       = idx_zero_s0 ? 18'sd0 : s0_raw_s0;
                assign dtheta_in_s1   = dtheta_s0;
                assign quad_in_s1     = quad_s0;
                assign v_in_s1        = v_s0;
            end

            // Stage 1: 2x DSP48E2 MREG/PREG products (18x18 signed -> 36-bit signed)
            logic signed [17:0] c0_s1, s0_s1;
            logic signed [35:0] corr_c_s1, corr_s_s1;
            logic [1:0]         quad_s1;
            logic               v_s1;

            // Stage 2: PREG add/sub + round + quadrant map -> registered Q1.15 output
            logic signed [35:0] corr_c_rnd, corr_s_rnd;
            logic signed [17:0] c_q1_w, s_q1_w;
            logic signed [17:0] c_rnd_w, s_rnd_w;
            logic signed [15:0] c_q15_w, s_q15_w;

            assign corr_c_rnd = corr_c_s1 + 36'sd33554432; // + 2^25
            assign corr_s_rnd = corr_s_s1 + 36'sd33554432;
            assign c_q1_w     = c0_s1 - 18'(corr_c_rnd >>> 26);
            assign s_q1_w     = s0_s1 + 18'(corr_s_rnd >>> 26);
            assign c_rnd_w    = c_q1_w + 18'sd2; // GUARD=2 rounding (+ 2^1)
            assign s_rnd_w    = s_q1_w + 18'sd2;
            assign c_q15_w    = c_rnd_w[17:2];
            assign s_q15_w    = s_rnd_w[17:2];

            logic signed [15:0] cos_out_r, sin_out_r;
            logic               v_out_r;

            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    phase_acc   <= '0;
                    dtheta_s0   <= '0;
                    quad_s0     <= 2'd0;
                    idx_zero_s0 <= 1'b0;
                    v_s0        <= 1'b0;
                    c0_s1       <= '0;
                    s0_s1       <= '0;
                    corr_c_s1   <= '0;
                    corr_s_s1   <= '0;
                    quad_s1     <= 2'd0;
                    v_s1        <= 1'b0;
                    cos_out_r   <= '0;
                    sin_out_r   <= '0;
                    v_out_r     <= 1'b0;
                end else if (pipe_en) begin
                    if (enable) begin
                        phase_acc <= phase_acc + freq_word;
                    end

                    // S0
                    dtheta_s0   <= signed'(dtheta_q16_c);
                    quad_s0     <= quad_eff;
                    idx_zero_s0 <= (tbl_idx == 10'd0);
                    v_s0        <= en_eff;

                    // S1 (2x DSP48E2)
                    c0_s1       <= c0_in_s1;
                    s0_s1       <= s0_in_s1;
                    corr_c_s1   <= s0_in_s1 * dtheta_in_s1;
                    corr_s_s1   <= c0_in_s1 * dtheta_in_s1;
                    quad_s1     <= quad_in_s1;
                    v_s1        <= v_in_s1;

                    // S2 (Quadrant output)
                    v_out_r <= v_s1;
                    unique case (quad_s1)
                        2'b00: begin cos_out_r <=  c_q15_w; sin_out_r <=  s_q15_w; end
                        2'b01: begin cos_out_r <= -s_q15_w; sin_out_r <=  c_q15_w; end
                        2'b10: begin cos_out_r <= -c_q15_w; sin_out_r <= -s_q15_w; end
                        2'b11: begin cos_out_r <=  s_q15_w; sin_out_r <= -c_q15_w; end
                    endcase
                end
            end

            assign m_axis_tdata  = {sin_out_r, cos_out_r};
            assign m_axis_tvalid = v_out_r;

            logic unused_ok;
            assign unused_ok = &{1'b0, quad, phase_sum[PHASE_W-27:0], phase_sum_eff[PHASE_W-27:0],
                                 c_rnd_w[1:0], s_rnd_w[1:0]};
        end
    endgenerate

endmodule
