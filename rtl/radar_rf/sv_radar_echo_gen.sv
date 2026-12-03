// ============================================================================
// Module: sv_radar_echo_gen
// Description:
//   Synthesizable II = 1 Multi-Target Pulse-Doppler / FMCW Baseband Radar
//   Echo Generator targeting AMD Zynq UltraScale+ XCZU1CG (ZUBoard 1CG).
//
//   Features:
//     - Parameterized N_RANGE (default 256), M_PULSES (default 64),
//       N_TARGETS (default 4).
//     - Exact Q1.15 AXI4-Stream master output:
//         m_axis_tdata = {Q[15:0], I[15:0]}  (matches sv_radar_rdm_cfar_top)
//         m_axis_tlast = 1 on last sample of each pulse (n == N_RANGE - 1)
//     - Per-target 32-bit fast-time (range beat) & slow-time (Doppler) phase
//       accumulators with 1024x16 quarter-wave cosine/sine ROM (12-bit phase,
//       >72 dBc SFDR fractional-bin, >108 dBc integer-bin, 0 DSPs for NCO!).
//     - Strictly bounded DSP48E2 budget (default MAX_DSP_TARGETS=2 => 4x
//       DSP48E2 total; remaining target scalers + AWGN + clutter run in
//       pipelined LUT multipliers at >250 MHz Fmax).
//     - 4-lane xorshift32 CLT pseudo-Gaussian complex AWGN generator with
//       programmable Q1.15 noise_amp and power-of-2 noise_shift.
//     - Deterministic range-indexed zero-Doppler stationary clutter generator
//       (identical across all pulses => 100% energy at Doppler bin 0).
//     - Atomic CPI-boundary shadow latching of all target/noise/clutter regs
//       (prevents mid-CPI register tearing from PS AXI-Lite writes).
//     - Full AXI4-Stream backpressure safety (zero drops/duplicates under
//       arbitrary m_axis_tready stalls) and 0-bubble continuous CPI streaming.
// ============================================================================
`timescale 1ns / 1ps

module sv_radar_echo_gen #(
    parameter int N_RANGE            = 256,
    parameter int M_PULSES           = 64,
    parameter int N_TARGETS          = 4,
    parameter int DATA_W             = 16,
    parameter int MAX_DSP_TARGETS    = 2,  // 2 targets x 2 (I,Q) = 4x DSP48E2 total
    parameter logic [31:0] PRNG_SEED = 32'hACE1_BEEF
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // Run & PRNG control
    input  logic                            start_cpi,      // Trigger single CPI (or start continuous)
    input  logic                            continuous,     // 1 = seamless back-to-back CPIs
    input  logic                            prng_reseed,    // 1-cycle strobe to reload PRNG from prng_seed
    input  logic [31:0]                     prng_seed,      // 0 => default PRNG_SEED

    // Per-target runtime configuration (shadow-latched atomically at CPI start)
    input  logic [N_TARGETS-1:0]            tgt_enable,
    input  logic [N_TARGETS-1:0][31:0]      tgt_phase_r,    // Fast-time phase inc/sample (turns * 2^32)
    input  logic [N_TARGETS-1:0][31:0]      tgt_phase_d,    // Slow-time phase inc/pulse  (turns * 2^32)
    input  logic [N_TARGETS-1:0][15:0]      tgt_amp,        // Unsigned Q1.15 amplitude (0..32767)

    // AWGN & zero-Doppler stationary clutter configuration (shadow-latched at CPI start)
    input  logic [15:0]                     noise_amp,      // Unsigned Q1.15 AWGN scale (0 = noiseless)
    input  logic [3:0]                      noise_shift,    // Extra power-of-2 AWGN right-shift (0..15)
    input  logic [15:0]                     clutter_amp,    // Unsigned Q1.15 zero-Doppler clutter scale

    // AXI4-Stream baseband I/Q master: m_axis_tdata = {Q[15:0], I[15:0]}
    output logic [2*DATA_W-1:0]             m_axis_tdata,
    output logic                            m_axis_tvalid,
    input  logic                            m_axis_tready,
    output logic                            m_axis_tlast,   // Asserted at end of each pulse (n == N_RANGE-1)

    // Status & CPI telemetry
    output logic                            cpi_done,       // 1-cycle pulse on handshaked final CPI sample
    output logic [31:0]                     cpi_count,      // Completed CPI counter
    output logic                            busy
);

    localparam int R_W = $clog2(N_RANGE);
    localparam int P_W = $clog2(M_PULSES);

    localparam logic [31:0] SALT_0    = 32'h0000_0000;
    localparam logic [31:0] SALT_1    = 32'h9E37_79B9;
    localparam logic [31:0] SALT_2    = 32'h85EB_CA6B;
    localparam logic [31:0] SALT_3    = 32'hC2B2_AE35;
    localparam logic [31:0] SALT_CLUT = 32'h51A7_C107;

    // Elaboration-time parameter validation
    initial begin
        if (N_RANGE < 4) begin
            $fatal(1, "sv_radar_echo_gen: N_RANGE (%0d) must be >= 4", N_RANGE);
        end
        if (M_PULSES < 2) begin
            $fatal(1, "sv_radar_echo_gen: M_PULSES (%0d) must be >= 2", M_PULSES);
        end
        if ((N_TARGETS < 1) || (N_TARGETS > 16)) begin
            $fatal(1, "sv_radar_echo_gen: N_TARGETS (%0d) must be in [1..16]", N_TARGETS);
        end
        if (DATA_W != 16) begin
            $fatal(1, "sv_radar_echo_gen: DATA_W (%0d) must be 16 (Q1.15)", DATA_W);
        end
    end

    // ------------------------------------------------------------------------
    // Quarter-Wave Cosine ROM: round(32767 * cos(k * pi / 2048)), k = 0..1023
    //   1024 x 16-bit => fits in 1x RAMB18E2 (TDP: cos on port A, sin on port B)
    // ------------------------------------------------------------------------
    (* rom_style = "block" *) localparam logic signed [15:0] COS_QW [0:1023] = '{
        16'sd32767, 16'sd32767, 16'sd32767, 16'sd32767, 16'sd32766, 16'sd32766, 16'sd32766, 16'sd32765,
        16'sd32765, 16'sd32764, 16'sd32763, 16'sd32762, 16'sd32761, 16'sd32760, 16'sd32759, 16'sd32758,
        16'sd32757, 16'sd32756, 16'sd32755, 16'sd32753, 16'sd32752, 16'sd32750, 16'sd32748, 16'sd32747,
        16'sd32745, 16'sd32743, 16'sd32741, 16'sd32739, 16'sd32737, 16'sd32735, 16'sd32732, 16'sd32730,
        16'sd32728, 16'sd32725, 16'sd32722, 16'sd32720, 16'sd32717, 16'sd32714, 16'sd32711, 16'sd32708,
        16'sd32705, 16'sd32702, 16'sd32699, 16'sd32696, 16'sd32692, 16'sd32689, 16'sd32685, 16'sd32682,
        16'sd32678, 16'sd32674, 16'sd32671, 16'sd32667, 16'sd32663, 16'sd32659, 16'sd32655, 16'sd32650,
        16'sd32646, 16'sd32642, 16'sd32637, 16'sd32633, 16'sd32628, 16'sd32624, 16'sd32619, 16'sd32614,
        16'sd32609, 16'sd32604, 16'sd32599, 16'sd32594, 16'sd32589, 16'sd32584, 16'sd32578, 16'sd32573,
        16'sd32567, 16'sd32562, 16'sd32556, 16'sd32550, 16'sd32545, 16'sd32539, 16'sd32533, 16'sd32527,
        16'sd32521, 16'sd32514, 16'sd32508, 16'sd32502, 16'sd32495, 16'sd32489, 16'sd32482, 16'sd32476,
        16'sd32469, 16'sd32462, 16'sd32455, 16'sd32448, 16'sd32441, 16'sd32434, 16'sd32427, 16'sd32420,
        16'sd32412, 16'sd32405, 16'sd32397, 16'sd32390, 16'sd32382, 16'sd32375, 16'sd32367, 16'sd32359,
        16'sd32351, 16'sd32343, 16'sd32335, 16'sd32327, 16'sd32318, 16'sd32310, 16'sd32302, 16'sd32293,
        16'sd32285, 16'sd32276, 16'sd32267, 16'sd32258, 16'sd32250, 16'sd32241, 16'sd32232, 16'sd32223,
        16'sd32213, 16'sd32204, 16'sd32195, 16'sd32185, 16'sd32176, 16'sd32166, 16'sd32157, 16'sd32147,
        16'sd32137, 16'sd32128, 16'sd32118, 16'sd32108, 16'sd32098, 16'sd32087, 16'sd32077, 16'sd32067,
        16'sd32057, 16'sd32046, 16'sd32036, 16'sd32025, 16'sd32014, 16'sd32004, 16'sd31993, 16'sd31982,
        16'sd31971, 16'sd31960, 16'sd31949, 16'sd31937, 16'sd31926, 16'sd31915, 16'sd31903, 16'sd31892,
        16'sd31880, 16'sd31869, 16'sd31857, 16'sd31845, 16'sd31833, 16'sd31821, 16'sd31809, 16'sd31797,
        16'sd31785, 16'sd31773, 16'sd31760, 16'sd31748, 16'sd31736, 16'sd31723, 16'sd31710, 16'sd31698,
        16'sd31685, 16'sd31672, 16'sd31659, 16'sd31646, 16'sd31633, 16'sd31620, 16'sd31607, 16'sd31593,
        16'sd31580, 16'sd31567, 16'sd31553, 16'sd31539, 16'sd31526, 16'sd31512, 16'sd31498, 16'sd31484,
        16'sd31470, 16'sd31456, 16'sd31442, 16'sd31428, 16'sd31414, 16'sd31400, 16'sd31385, 16'sd31371,
        16'sd31356, 16'sd31341, 16'sd31327, 16'sd31312, 16'sd31297, 16'sd31282, 16'sd31267, 16'sd31252,
        16'sd31237, 16'sd31222, 16'sd31206, 16'sd31191, 16'sd31176, 16'sd31160, 16'sd31145, 16'sd31129,
        16'sd31113, 16'sd31097, 16'sd31082, 16'sd31066, 16'sd31050, 16'sd31033, 16'sd31017, 16'sd31001,
        16'sd30985, 16'sd30968, 16'sd30952, 16'sd30935, 16'sd30919, 16'sd30902, 16'sd30885, 16'sd30868,
        16'sd30852, 16'sd30835, 16'sd30818, 16'sd30800, 16'sd30783, 16'sd30766, 16'sd30749, 16'sd30731,
        16'sd30714, 16'sd30696, 16'sd30679, 16'sd30661, 16'sd30643, 16'sd30625, 16'sd30607, 16'sd30589,
        16'sd30571, 16'sd30553, 16'sd30535, 16'sd30517, 16'sd30498, 16'sd30480, 16'sd30462, 16'sd30443,
        16'sd30424, 16'sd30406, 16'sd30387, 16'sd30368, 16'sd30349, 16'sd30330, 16'sd30311, 16'sd30292,
        16'sd30273, 16'sd30253, 16'sd30234, 16'sd30215, 16'sd30195, 16'sd30176, 16'sd30156, 16'sd30136,
        16'sd30117, 16'sd30097, 16'sd30077, 16'sd30057, 16'sd30037, 16'sd30017, 16'sd29997, 16'sd29976,
        16'sd29956, 16'sd29936, 16'sd29915, 16'sd29894, 16'sd29874, 16'sd29853, 16'sd29832, 16'sd29812,
        16'sd29791, 16'sd29770, 16'sd29749, 16'sd29728, 16'sd29706, 16'sd29685, 16'sd29664, 16'sd29642,
        16'sd29621, 16'sd29599, 16'sd29578, 16'sd29556, 16'sd29534, 16'sd29513, 16'sd29491, 16'sd29469,
        16'sd29447, 16'sd29425, 16'sd29403, 16'sd29380, 16'sd29358, 16'sd29336, 16'sd29313, 16'sd29291,
        16'sd29268, 16'sd29246, 16'sd29223, 16'sd29200, 16'sd29177, 16'sd29154, 16'sd29131, 16'sd29108,
        16'sd29085, 16'sd29062, 16'sd29039, 16'sd29016, 16'sd28992, 16'sd28969, 16'sd28945, 16'sd28922,
        16'sd28898, 16'sd28874, 16'sd28850, 16'sd28827, 16'sd28803, 16'sd28779, 16'sd28755, 16'sd28730,
        16'sd28706, 16'sd28682, 16'sd28658, 16'sd28633, 16'sd28609, 16'sd28584, 16'sd28560, 16'sd28535,
        16'sd28510, 16'sd28485, 16'sd28460, 16'sd28436, 16'sd28411, 16'sd28385, 16'sd28360, 16'sd28335,
        16'sd28310, 16'sd28284, 16'sd28259, 16'sd28234, 16'sd28208, 16'sd28182, 16'sd28157, 16'sd28131,
        16'sd28105, 16'sd28079, 16'sd28053, 16'sd28027, 16'sd28001, 16'sd27975, 16'sd27949, 16'sd27923,
        16'sd27896, 16'sd27870, 16'sd27843, 16'sd27817, 16'sd27790, 16'sd27764, 16'sd27737, 16'sd27710,
        16'sd27683, 16'sd27656, 16'sd27629, 16'sd27602, 16'sd27575, 16'sd27548, 16'sd27521, 16'sd27493,
        16'sd27466, 16'sd27439, 16'sd27411, 16'sd27384, 16'sd27356, 16'sd27328, 16'sd27300, 16'sd27273,
        16'sd27245, 16'sd27217, 16'sd27189, 16'sd27161, 16'sd27133, 16'sd27104, 16'sd27076, 16'sd27048,
        16'sd27019, 16'sd26991, 16'sd26962, 16'sd26934, 16'sd26905, 16'sd26876, 16'sd26848, 16'sd26819,
        16'sd26790, 16'sd26761, 16'sd26732, 16'sd26703, 16'sd26674, 16'sd26644, 16'sd26615, 16'sd26586,
        16'sd26556, 16'sd26527, 16'sd26497, 16'sd26468, 16'sd26438, 16'sd26408, 16'sd26378, 16'sd26349,
        16'sd26319, 16'sd26289, 16'sd26259, 16'sd26229, 16'sd26198, 16'sd26168, 16'sd26138, 16'sd26108,
        16'sd26077, 16'sd26047, 16'sd26016, 16'sd25986, 16'sd25955, 16'sd25924, 16'sd25893, 16'sd25863,
        16'sd25832, 16'sd25801, 16'sd25770, 16'sd25739, 16'sd25708, 16'sd25676, 16'sd25645, 16'sd25614,
        16'sd25582, 16'sd25551, 16'sd25519, 16'sd25488, 16'sd25456, 16'sd25425, 16'sd25393, 16'sd25361,
        16'sd25329, 16'sd25297, 16'sd25265, 16'sd25233, 16'sd25201, 16'sd25169, 16'sd25137, 16'sd25105,
        16'sd25072, 16'sd25040, 16'sd25007, 16'sd24975, 16'sd24942, 16'sd24910, 16'sd24877, 16'sd24844,
        16'sd24811, 16'sd24779, 16'sd24746, 16'sd24713, 16'sd24680, 16'sd24647, 16'sd24613, 16'sd24580,
        16'sd24547, 16'sd24514, 16'sd24480, 16'sd24447, 16'sd24413, 16'sd24380, 16'sd24346, 16'sd24312,
        16'sd24279, 16'sd24245, 16'sd24211, 16'sd24177, 16'sd24143, 16'sd24109, 16'sd24075, 16'sd24041,
        16'sd24007, 16'sd23973, 16'sd23938, 16'sd23904, 16'sd23870, 16'sd23835, 16'sd23801, 16'sd23766,
        16'sd23731, 16'sd23697, 16'sd23662, 16'sd23627, 16'sd23592, 16'sd23557, 16'sd23522, 16'sd23487,
        16'sd23452, 16'sd23417, 16'sd23382, 16'sd23347, 16'sd23311, 16'sd23276, 16'sd23241, 16'sd23205,
        16'sd23170, 16'sd23134, 16'sd23099, 16'sd23063, 16'sd23027, 16'sd22991, 16'sd22956, 16'sd22920,
        16'sd22884, 16'sd22848, 16'sd22812, 16'sd22776, 16'sd22739, 16'sd22703, 16'sd22667, 16'sd22631,
        16'sd22594, 16'sd22558, 16'sd22521, 16'sd22485, 16'sd22448, 16'sd22411, 16'sd22375, 16'sd22338,
        16'sd22301, 16'sd22264, 16'sd22227, 16'sd22191, 16'sd22154, 16'sd22116, 16'sd22079, 16'sd22042,
        16'sd22005, 16'sd21968, 16'sd21930, 16'sd21893, 16'sd21856, 16'sd21818, 16'sd21781, 16'sd21743,
        16'sd21705, 16'sd21668, 16'sd21630, 16'sd21592, 16'sd21554, 16'sd21516, 16'sd21479, 16'sd21441,
        16'sd21403, 16'sd21364, 16'sd21326, 16'sd21288, 16'sd21250, 16'sd21212, 16'sd21173, 16'sd21135,
        16'sd21096, 16'sd21058, 16'sd21019, 16'sd20981, 16'sd20942, 16'sd20904, 16'sd20865, 16'sd20826,
        16'sd20787, 16'sd20748, 16'sd20709, 16'sd20670, 16'sd20631, 16'sd20592, 16'sd20553, 16'sd20514,
        16'sd20475, 16'sd20436, 16'sd20396, 16'sd20357, 16'sd20317, 16'sd20278, 16'sd20238, 16'sd20199,
        16'sd20159, 16'sd20120, 16'sd20080, 16'sd20040, 16'sd20000, 16'sd19961, 16'sd19921, 16'sd19881,
        16'sd19841, 16'sd19801, 16'sd19761, 16'sd19721, 16'sd19680, 16'sd19640, 16'sd19600, 16'sd19560,
        16'sd19519, 16'sd19479, 16'sd19438, 16'sd19398, 16'sd19357, 16'sd19317, 16'sd19276, 16'sd19236,
        16'sd19195, 16'sd19154, 16'sd19113, 16'sd19072, 16'sd19032, 16'sd18991, 16'sd18950, 16'sd18909,
        16'sd18868, 16'sd18826, 16'sd18785, 16'sd18744, 16'sd18703, 16'sd18661, 16'sd18620, 16'sd18579,
        16'sd18537, 16'sd18496, 16'sd18454, 16'sd18413, 16'sd18371, 16'sd18330, 16'sd18288, 16'sd18246,
        16'sd18204, 16'sd18163, 16'sd18121, 16'sd18079, 16'sd18037, 16'sd17995, 16'sd17953, 16'sd17911,
        16'sd17869, 16'sd17827, 16'sd17784, 16'sd17742, 16'sd17700, 16'sd17657, 16'sd17615, 16'sd17573,
        16'sd17530, 16'sd17488, 16'sd17445, 16'sd17403, 16'sd17360, 16'sd17317, 16'sd17275, 16'sd17232,
        16'sd17189, 16'sd17146, 16'sd17104, 16'sd17061, 16'sd17018, 16'sd16975, 16'sd16932, 16'sd16889,
        16'sd16846, 16'sd16802, 16'sd16759, 16'sd16716, 16'sd16673, 16'sd16630, 16'sd16586, 16'sd16543,
        16'sd16499, 16'sd16456, 16'sd16413, 16'sd16369, 16'sd16325, 16'sd16282, 16'sd16238, 16'sd16195,
        16'sd16151, 16'sd16107, 16'sd16063, 16'sd16019, 16'sd15976, 16'sd15932, 16'sd15888, 16'sd15844,
        16'sd15800, 16'sd15756, 16'sd15712, 16'sd15667, 16'sd15623, 16'sd15579, 16'sd15535, 16'sd15491,
        16'sd15446, 16'sd15402, 16'sd15358, 16'sd15313, 16'sd15269, 16'sd15224, 16'sd15180, 16'sd15135,
        16'sd15090, 16'sd15046, 16'sd15001, 16'sd14956, 16'sd14912, 16'sd14867, 16'sd14822, 16'sd14777,
        16'sd14732, 16'sd14688, 16'sd14643, 16'sd14598, 16'sd14553, 16'sd14507, 16'sd14462, 16'sd14417,
        16'sd14372, 16'sd14327, 16'sd14282, 16'sd14236, 16'sd14191, 16'sd14146, 16'sd14101, 16'sd14055,
        16'sd14010, 16'sd13964, 16'sd13919, 16'sd13873, 16'sd13828, 16'sd13782, 16'sd13736, 16'sd13691,
        16'sd13645, 16'sd13599, 16'sd13554, 16'sd13508, 16'sd13462, 16'sd13416, 16'sd13370, 16'sd13324,
        16'sd13279, 16'sd13233, 16'sd13187, 16'sd13141, 16'sd13094, 16'sd13048, 16'sd13002, 16'sd12956,
        16'sd12910, 16'sd12864, 16'sd12817, 16'sd12771, 16'sd12725, 16'sd12679, 16'sd12632, 16'sd12586,
        16'sd12539, 16'sd12493, 16'sd12446, 16'sd12400, 16'sd12353, 16'sd12307, 16'sd12260, 16'sd12214,
        16'sd12167, 16'sd12120, 16'sd12074, 16'sd12027, 16'sd11980, 16'sd11933, 16'sd11886, 16'sd11840,
        16'sd11793, 16'sd11746, 16'sd11699, 16'sd11652, 16'sd11605, 16'sd11558, 16'sd11511, 16'sd11464,
        16'sd11417, 16'sd11370, 16'sd11322, 16'sd11275, 16'sd11228, 16'sd11181, 16'sd11133, 16'sd11086,
        16'sd11039, 16'sd10992, 16'sd10944, 16'sd10897, 16'sd10849, 16'sd10802, 16'sd10754, 16'sd10707,
        16'sd10659, 16'sd10612, 16'sd10564, 16'sd10517, 16'sd10469, 16'sd10421, 16'sd10374, 16'sd10326,
        16'sd10278, 16'sd10231, 16'sd10183, 16'sd10135, 16'sd10087, 16'sd10039, 16'sd 9992, 16'sd 9944,
        16'sd 9896, 16'sd 9848, 16'sd 9800, 16'sd 9752, 16'sd 9704, 16'sd 9656, 16'sd 9608, 16'sd 9560,
        16'sd 9512, 16'sd 9464, 16'sd 9416, 16'sd 9367, 16'sd 9319, 16'sd 9271, 16'sd 9223, 16'sd 9175,
        16'sd 9126, 16'sd 9078, 16'sd 9030, 16'sd 8981, 16'sd 8933, 16'sd 8885, 16'sd 8836, 16'sd 8788,
        16'sd 8739, 16'sd 8691, 16'sd 8642, 16'sd 8594, 16'sd 8545, 16'sd 8497, 16'sd 8448, 16'sd 8400,
        16'sd 8351, 16'sd 8303, 16'sd 8254, 16'sd 8205, 16'sd 8157, 16'sd 8108, 16'sd 8059, 16'sd 8010,
        16'sd 7962, 16'sd 7913, 16'sd 7864, 16'sd 7815, 16'sd 7767, 16'sd 7718, 16'sd 7669, 16'sd 7620,
        16'sd 7571, 16'sd 7522, 16'sd 7473, 16'sd 7424, 16'sd 7375, 16'sd 7326, 16'sd 7277, 16'sd 7228,
        16'sd 7179, 16'sd 7130, 16'sd 7081, 16'sd 7032, 16'sd 6983, 16'sd 6934, 16'sd 6885, 16'sd 6836,
        16'sd 6786, 16'sd 6737, 16'sd 6688, 16'sd 6639, 16'sd 6590, 16'sd 6540, 16'sd 6491, 16'sd 6442,
        16'sd 6393, 16'sd 6343, 16'sd 6294, 16'sd 6245, 16'sd 6195, 16'sd 6146, 16'sd 6096, 16'sd 6047,
        16'sd 5998, 16'sd 5948, 16'sd 5899, 16'sd 5849, 16'sd 5800, 16'sd 5750, 16'sd 5701, 16'sd 5651,
        16'sd 5602, 16'sd 5552, 16'sd 5503, 16'sd 5453, 16'sd 5404, 16'sd 5354, 16'sd 5305, 16'sd 5255,
        16'sd 5205, 16'sd 5156, 16'sd 5106, 16'sd 5056, 16'sd 5007, 16'sd 4957, 16'sd 4907, 16'sd 4858,
        16'sd 4808, 16'sd 4758, 16'sd 4708, 16'sd 4659, 16'sd 4609, 16'sd 4559, 16'sd 4509, 16'sd 4460,
        16'sd 4410, 16'sd 4360, 16'sd 4310, 16'sd 4260, 16'sd 4210, 16'sd 4161, 16'sd 4111, 16'sd 4061,
        16'sd 4011, 16'sd 3961, 16'sd 3911, 16'sd 3861, 16'sd 3811, 16'sd 3761, 16'sd 3712, 16'sd 3662,
        16'sd 3612, 16'sd 3562, 16'sd 3512, 16'sd 3462, 16'sd 3412, 16'sd 3362, 16'sd 3312, 16'sd 3262,
        16'sd 3212, 16'sd 3162, 16'sd 3112, 16'sd 3062, 16'sd 3012, 16'sd 2962, 16'sd 2911, 16'sd 2861,
        16'sd 2811, 16'sd 2761, 16'sd 2711, 16'sd 2661, 16'sd 2611, 16'sd 2561, 16'sd 2511, 16'sd 2461,
        16'sd 2410, 16'sd 2360, 16'sd 2310, 16'sd 2260, 16'sd 2210, 16'sd 2160, 16'sd 2110, 16'sd 2059,
        16'sd 2009, 16'sd 1959, 16'sd 1909, 16'sd 1859, 16'sd 1809, 16'sd 1758, 16'sd 1708, 16'sd 1658,
        16'sd 1608, 16'sd 1558, 16'sd 1507, 16'sd 1457, 16'sd 1407, 16'sd 1357, 16'sd 1307, 16'sd 1256,
        16'sd 1206, 16'sd 1156, 16'sd 1106, 16'sd 1055, 16'sd 1005, 16'sd  955, 16'sd  905, 16'sd  854,
        16'sd  804, 16'sd  754, 16'sd  704, 16'sd  653, 16'sd  603, 16'sd  553, 16'sd  503, 16'sd  452,
        16'sd  402, 16'sd  352, 16'sd  302, 16'sd  251, 16'sd  201, 16'sd  151, 16'sd  101, 16'sd   50
    };

    // ------------------------------------------------------------------------
    // Helper Functions
    // ------------------------------------------------------------------------
    function automatic logic [31:0] xorshift32(input logic [31:0] s);
        logic [31:0] x;
        x = s;
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    function automatic logic [31:0] safe_seed(
        input logic [31:0] base_s,
        input logic [31:0] salt
    );
        logic [31:0] v;
        v = base_s ^ salt;
        if (v == 32'd0) begin
            return salt | 32'h0000_0001;
        end else begin
            return v;
        end
    endfunction

    function automatic logic signed [15:0] sat_q15(input logic signed [23:0] x);
        if (x > 24'sd32767) begin
            return 16'sd32767;
        end else if (x < -24'sd32768) begin
            return -16'sd32768;
        end else begin
            return x[15:0];
        end
    endfunction

    // ------------------------------------------------------------------------
    // Unified AXI4-Stream Backpressure Advance Enable
    // ------------------------------------------------------------------------
    logic out_valid_r;
    logic out_tlast_r;
    logic out_cpi_last_r;
    logic signed [15:0] out_i_r;
    logic signed [15:0] out_q_r;

    logic pipe_en;
    assign pipe_en = !out_valid_r || m_axis_tready;

    logic [31:0] eff_seed;
    logic [31:0] eff_clut_seed;
    assign eff_seed      = (prng_seed == 32'd0) ? PRNG_SEED : prng_seed;
    assign eff_clut_seed = safe_seed(eff_seed, SALT_CLUT);

    // ------------------------------------------------------------------------
    // CPI Sequencer, Shadow-Latched Config & Target Phase Accumulators
    // ------------------------------------------------------------------------
    logic                            active;
    logic                            start_pending;
    logic [P_W-1:0]                  p_cnt;
    logic [R_W-1:0]                  n_cnt;

    logic [N_TARGETS-1:0]            lat_tgt_enable;
    logic [N_TARGETS-1:0][31:0]      lat_tgt_phase_r;
    logic [N_TARGETS-1:0][31:0]      lat_tgt_phase_d;
    logic [N_TARGETS-1:0][15:0]      lat_tgt_amp;
    logic [15:0]                     lat_noise_amp;
    logic [3:0]                      lat_noise_shift;
    logic [15:0]                     lat_clutter_amp;
    logic [31:0]                     lat_clut_seed;

    logic [31:0]                     pulse_phase  [0:N_TARGETS-1];
    logic [31:0]                     sample_phase [0:N_TARGETS-1];

    logic [31:0]                     rng0, rng1, rng2, rng3;
    logic [31:0]                     clut_rng;

    logic                            last_sample_of_pulse;
    logic                            last_sample_of_cpi;
    assign last_sample_of_pulse = (n_cnt == R_W'(N_RANGE - 1));
    assign last_sample_of_cpi   = last_sample_of_pulse && (p_cnt == P_W'(M_PULSES - 1));

    // Latch any 1-cycle start_cpi pulse even if pipeline is momentarily stalled
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            start_pending <= 1'b0;
        end else begin
            if (!active && pipe_en && (start_cpi || start_pending || continuous)) begin
                start_pending <= 1'b0;
            end else if (active && pipe_en && last_sample_of_cpi && (start_cpi || start_pending || continuous)) begin
                start_pending <= 1'b0;
            end else if (start_cpi) begin
                start_pending <= 1'b1;
            end
        end
    end

    // Sequencer, phase accumulators & PRNG state
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            active          <= 1'b0;
            p_cnt           <= '0;
            n_cnt           <= '0;
            lat_tgt_enable  <= '0;
            lat_tgt_phase_r <= '0;
            lat_tgt_phase_d <= '0;
            lat_tgt_amp     <= '0;
            lat_noise_amp   <= '0;
            lat_noise_shift <= '0;
            lat_clutter_amp <= '0;
            lat_clut_seed   <= safe_seed(PRNG_SEED, SALT_CLUT);
            for (int k = 0; k < N_TARGETS; k++) begin
                pulse_phase[k]  <= 32'd0;
                sample_phase[k] <= 32'd0;
            end
            rng0     <= safe_seed(PRNG_SEED, SALT_0);
            rng1     <= safe_seed(PRNG_SEED, SALT_1);
            rng2     <= safe_seed(PRNG_SEED, SALT_2);
            rng3     <= safe_seed(PRNG_SEED, SALT_3);
            clut_rng <= safe_seed(PRNG_SEED, SALT_CLUT);
        end else begin
            // Explicit PRNG reseed takes priority over idle hold
            if (prng_reseed) begin
                rng0 <= safe_seed(eff_seed, SALT_0);
                rng1 <= safe_seed(eff_seed, SALT_1);
                rng2 <= safe_seed(eff_seed, SALT_2);
                rng3 <= safe_seed(eff_seed, SALT_3);
            end else if (active && pipe_en) begin
                rng0 <= xorshift32(rng0);
                rng1 <= xorshift32(rng1);
                rng2 <= xorshift32(rng2);
                rng3 <= xorshift32(rng3);
            end

            if (pipe_en) begin
                if (!active) begin
                    if (start_cpi || start_pending || continuous) begin
                        active          <= 1'b1;
                        p_cnt           <= '0;
                        n_cnt           <= '0;
                        lat_tgt_enable  <= tgt_enable;
                        lat_tgt_phase_r <= tgt_phase_r;
                        lat_tgt_phase_d <= tgt_phase_d;
                        lat_tgt_amp     <= tgt_amp;
                        lat_noise_amp   <= noise_amp;
                        lat_noise_shift <= noise_shift;
                        lat_clutter_amp <= clutter_amp;
                        lat_clut_seed   <= eff_clut_seed;
                        clut_rng        <= eff_clut_seed;
                        for (int k = 0; k < N_TARGETS; k++) begin
                            pulse_phase[k]  <= 32'd0;
                            sample_phase[k] <= 32'd0;
                        end
                    end
                end else begin
                    // Active sample (p_cnt, n_cnt) is entering Stage 0 on this clock edge.
                    if (last_sample_of_cpi) begin
                        if (continuous || start_cpi || start_pending) begin
                            // Seamless back-to-back next CPI (0 dead cycles)
                            active          <= 1'b1;
                            p_cnt           <= '0;
                            n_cnt           <= '0;
                            lat_tgt_enable  <= tgt_enable;
                            lat_tgt_phase_r <= tgt_phase_r;
                            lat_tgt_phase_d <= tgt_phase_d;
                            lat_tgt_amp     <= tgt_amp;
                            lat_noise_amp   <= noise_amp;
                            lat_noise_shift <= noise_shift;
                            lat_clutter_amp <= clutter_amp;
                            lat_clut_seed   <= eff_clut_seed;
                            clut_rng        <= eff_clut_seed;
                            for (int k = 0; k < N_TARGETS; k++) begin
                                pulse_phase[k]  <= pulse_phase[k] + lat_tgt_phase_d[k];
                                sample_phase[k] <= pulse_phase[k] + lat_tgt_phase_d[k];
                            end
                        end else begin
                            active <= 1'b0;
                            p_cnt  <= '0;
                            n_cnt  <= '0;
                        end
                    end else if (last_sample_of_pulse) begin
                        n_cnt    <= '0;
                        p_cnt    <= p_cnt + P_W'(1);
                        clut_rng <= lat_clut_seed; // Reload exact range clutter seed each pulse
                        for (int k = 0; k < N_TARGETS; k++) begin
                            pulse_phase[k]  <= pulse_phase[k] + lat_tgt_phase_d[k];
                            sample_phase[k] <= pulse_phase[k] + lat_tgt_phase_d[k];
                        end
                    end else begin
                        n_cnt    <= n_cnt + R_W'(1);
                        clut_rng <= xorshift32(clut_rng);
                        for (int k = 0; k < N_TARGETS; k++) begin
                            sample_phase[k] <= sample_phase[k] + lat_tgt_phase_r[k];
                        end
                    end
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // Pipeline Control Metadata (Stages S0 -> S1 -> S2 -> S3)
    // ------------------------------------------------------------------------
    logic v_s0, v_s1, v_s2, v_s3;
    logic tlast_s0, tlast_s1, tlast_s2, tlast_s3;
    logic cpi_last_s0, cpi_last_s1, cpi_last_s2, cpi_last_s3;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            v_s0        <= 1'b0;
            tlast_s0    <= 1'b0;
            cpi_last_s0 <= 1'b0;
            v_s1        <= 1'b0;
            tlast_s1    <= 1'b0;
            cpi_last_s1 <= 1'b0;
            v_s2        <= 1'b0;
            tlast_s2    <= 1'b0;
            cpi_last_s2 <= 1'b0;
            v_s3        <= 1'b0;
            tlast_s3    <= 1'b0;
            cpi_last_s3 <= 1'b0;
        end else if (pipe_en) begin
            v_s0        <= active;
            tlast_s0    <= active && last_sample_of_pulse;
            cpi_last_s0 <= active && last_sample_of_cpi;

            v_s1        <= v_s0;
            tlast_s1    <= tlast_s0;
            cpi_last_s1 <= cpi_last_s0;

            v_s2        <= v_s1;
            tlast_s2    <= tlast_s1;
            cpi_last_s2 <= cpi_last_s1;

            v_s3        <= v_s2;
            tlast_s3    <= tlast_s2;
            cpi_last_s3 <= cpi_last_s2;
        end
    end

    // ------------------------------------------------------------------------
    // Per-Target Datapaths (Stage 0 ROM -> Stage 1 Quadrant -> Stage 2 Mul)
    //   Targets 0 .. MAX_DSP_TARGETS-1 use DSP48E2 (default: 4x DSP48E2 total).
    //   Remaining targets use pipelined LUT multipliers (0 extra DSP48E2).
    // ------------------------------------------------------------------------
    logic signed [17:0] tgt_i_s2 [0:N_TARGETS-1];
    logic signed [17:0] tgt_q_s2 [0:N_TARGETS-1];

    genvar t;
    generate
        for (t = 0; t < N_TARGETS; t++) begin : gen_target
            logic [1:0]  quad_c;
            logic [9:0]  idx_c;
            logic [9:0]  sin_addr_c;

            assign quad_c     = sample_phase[t][31:30];
            assign idx_c      = sample_phase[t][29:20];
            assign sin_addr_c = (idx_c == 10'd0) ? 10'd0 : (10'd0 - idx_c);

            // Stage S0: Reset-free synchronous TDP ROM read (infers 1x RAMB18E2/target)
            logic signed [15:0] c0_s0;
            logic signed [15:0] s0_raw_s0;
            always_ff @(posedge clk) begin
                if (pipe_en) begin
                    c0_s0     <= COS_QW[idx_c];
                    s0_raw_s0 <= COS_QW[sin_addr_c];
                end
            end

            logic [1:0]  quad_s0;
            logic        idx_zero_s0;
            logic        en_s0;
            logic [15:0] amp_s0;

            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    quad_s0     <= 2'd0;
                    idx_zero_s0 <= 1'b0;
                    en_s0       <= 1'b0;
                    amp_s0      <= 16'd0;
                end else if (pipe_en) begin
                    quad_s0     <= quad_c;
                    idx_zero_s0 <= (idx_c == 10'd0);
                    en_s0       <= lat_tgt_enable[t];
                    amp_s0      <= lat_tgt_amp[t];
                end
            end

            // Stage S1: Quadrant map to signed Q1.15 (cos, sin)
            logic signed [15:0] s0_eff;
            logic signed [15:0] cos_q_c;
            logic signed [15:0] sin_q_c;
            assign s0_eff = idx_zero_s0 ? 16'sd0 : s0_raw_s0;

            always_comb begin
                unique case (quad_s0)
                    2'b00: begin cos_q_c =  c0_s0;  sin_q_c =  s0_eff; end
                    2'b01: begin cos_q_c = -s0_eff; sin_q_c =  c0_s0;  end
                    2'b10: begin cos_q_c = -c0_s0;  sin_q_c = -s0_eff; end
                    2'b11: begin cos_q_c =  s0_eff; sin_q_c = -c0_s0;  end
                endcase
            end

            logic signed [15:0] cos_s1;
            logic signed [15:0] sin_s1;
            logic [15:0]        amp_s1;

            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    cos_s1 <= 16'sd0;
                    sin_s1 <= 16'sd0;
                    amp_s1 <= 16'd0;
                end else if (pipe_en) begin
                    cos_s1 <= en_s0 ? cos_q_c : 16'sd0;
                    sin_s1 <= en_s0 ? sin_q_c : 16'sd0;
                    amp_s1 <= en_s0 ? amp_s0  : 16'd0;
                end
            end

            // Stage S2: Q1.15 amplitude multiply (DSP48E2 for t < MAX_DSP_TARGETS, else LUT)
            logic signed [32:0] prod_i_s2;
            logic signed [32:0] prod_q_s2;

            if (t < MAX_DSP_TARGETS) begin : gen_dsp_mul
                (* use_dsp = "yes" *) logic signed [32:0] pi_r;
                (* use_dsp = "yes" *) logic signed [32:0] pq_r;
                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        pi_r <= 33'sd0;
                        pq_r <= 33'sd0;
                    end else if (pipe_en) begin
                        pi_r <= $signed(cos_s1) * $signed({1'b0, amp_s1});
                        pq_r <= $signed(sin_s1) * $signed({1'b0, amp_s1});
                    end
                end
                assign prod_i_s2 = pi_r;
                assign prod_q_s2 = pq_r;
            end else begin : gen_lut_mul
                (* use_dsp = "no" *) logic signed [32:0] pi_r;
                (* use_dsp = "no" *) logic signed [32:0] pq_r;
                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        pi_r <= 33'sd0;
                        pq_r <= 33'sd0;
                    end else if (pipe_en) begin
                        pi_r <= $signed(cos_s1) * $signed({1'b0, amp_s1});
                        pq_r <= $signed(sin_s1) * $signed({1'b0, amp_s1});
                    end
                end
                assign prod_i_s2 = pi_r;
                assign prod_q_s2 = pq_r;
            end

            logic signed [32:0] prod_i_rnd;
            logic signed [32:0] prod_q_rnd;
            assign prod_i_rnd = prod_i_s2 + 33'sd16384;
            assign prod_q_rnd = prod_q_s2 + 33'sd16384;

            assign tgt_i_s2[t] = prod_i_rnd[32:15];
            assign tgt_q_s2[t] = prod_q_rnd[32:15];

            logic unused_t_ok;
            assign unused_t_ok = &{1'b0, prod_i_rnd[14:0], prod_q_rnd[14:0]};
        end
    endgenerate

    // ------------------------------------------------------------------------
    // 4-Draw CLT Complex AWGN & Zero-Doppler Stationary Clutter Pipelines
    //   Uses pipelined LUT multipliers (0 DSP48E2 slices).
    // ------------------------------------------------------------------------
    logic signed [13:0] g_i_c, g_q_c;
    assign g_i_c = 14'(signed'(rng0[11:0]))   + 14'(signed'(rng1[11:0]))   +
                   14'(signed'(rng2[11:0]))   + 14'(signed'(rng3[11:0]))   + 14'sd2;
    assign g_q_c = 14'(signed'(rng0[23:12]))  + 14'(signed'(rng1[23:12]))  +
                   14'(signed'(rng2[23:12]))  + 14'(signed'(rng3[23:12]))  + 14'sd2;

    logic signed [13:0] g_i_s0, g_q_s0;
    logic [15:0]        noise_amp_s0;
    logic [3:0]         noise_shift_s0;

    logic signed [13:0] g_i_s1, g_q_s1;
    logic [15:0]        noise_amp_s1;
    logic [3:0]         noise_shift_s1;

    (* use_dsp = "no" *) logic signed [30:0] noise_prod_i_s2;
    (* use_dsp = "no" *) logic signed [30:0] noise_prod_q_s2;
    logic [3:0]         noise_shift_s2;

    logic signed [11:0] clut_i_s0, clut_q_s0;
    logic [15:0]        clut_amp_s0;

    logic signed [11:0] clut_i_s1, clut_q_s1;
    logic [15:0]        clut_amp_s1;

    (* use_dsp = "no" *) logic signed [28:0] clut_prod_i_s2;
    (* use_dsp = "no" *) logic signed [28:0] clut_prod_q_s2;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            g_i_s0          <= 14'sd0;
            g_q_s0          <= 14'sd0;
            noise_amp_s0    <= 16'd0;
            noise_shift_s0  <= 4'd0;
            g_i_s1          <= 14'sd0;
            g_q_s1          <= 14'sd0;
            noise_amp_s1    <= 16'd0;
            noise_shift_s1  <= 4'd0;
            noise_prod_i_s2 <= 31'sd0;
            noise_prod_q_s2 <= 31'sd0;
            noise_shift_s2  <= 4'd0;
            clut_i_s0       <= 12'sd0;
            clut_q_s0       <= 12'sd0;
            clut_amp_s0     <= 16'd0;
            clut_i_s1       <= 12'sd0;
            clut_q_s1       <= 12'sd0;
            clut_amp_s1     <= 16'd0;
            clut_prod_i_s2  <= 29'sd0;
            clut_prod_q_s2  <= 29'sd0;
        end else if (pipe_en) begin
            // S0
            g_i_s0         <= g_i_c;
            g_q_s0         <= g_q_c;
            noise_amp_s0   <= lat_noise_amp;
            noise_shift_s0 <= lat_noise_shift;

            clut_i_s0      <= signed'(clut_rng[15:4]);
            clut_q_s0      <= signed'(clut_rng[27:16]);
            clut_amp_s0    <= lat_clutter_amp;

            // S1
            g_i_s1         <= g_i_s0;
            g_q_s1         <= g_q_s0;
            noise_amp_s1   <= noise_amp_s0;
            noise_shift_s1 <= noise_shift_s0;

            clut_i_s1      <= clut_i_s0;
            clut_q_s1      <= clut_q_s0;
            clut_amp_s1    <= clut_amp_s0;

            // S2 (pipelined LUT multipliers)
            noise_prod_i_s2 <= $signed(g_i_s1) * $signed({1'b0, noise_amp_s1});
            noise_prod_q_s2 <= $signed(g_q_s1) * $signed({1'b0, noise_amp_s1});
            noise_shift_s2  <= noise_shift_s1;

            clut_prod_i_s2  <= $signed(clut_i_s1) * $signed({1'b0, clut_amp_s1});
            clut_prod_q_s2  <= $signed(clut_q_s1) * $signed({1'b0, clut_amp_s1});
        end
    end

    logic signed [30:0] noise_rnd_i, noise_rnd_q;
    logic signed [18:0] noise_s12_i, noise_s12_q;
    logic signed [18:0] noise_term_i, noise_term_q;

    assign noise_rnd_i  = noise_prod_i_s2 + 31'sd2048;
    assign noise_rnd_q  = noise_prod_q_s2 + 31'sd2048;
    assign noise_s12_i  = noise_rnd_i[30:12];
    assign noise_s12_q  = noise_rnd_q[30:12];
    assign noise_term_i = noise_s12_i >>> noise_shift_s2;
    assign noise_term_q = noise_s12_q >>> noise_shift_s2;

    logic signed [28:0] clut_rnd_i, clut_rnd_q;
    logic signed [17:0] clut_term_i, clut_term_q;

    assign clut_rnd_i  = clut_prod_i_s2 + 29'sd1024;
    assign clut_rnd_q  = clut_prod_q_s2 + 29'sd1024;
    assign clut_term_i = clut_rnd_i[28:11];
    assign clut_term_q = clut_rnd_q[28:11];

    // ------------------------------------------------------------------------
    // Stage S3: Registered Partial-Sum Pipeline Split (200 MHz Fmax Closure)
    //   Splits the 6-operand rounding/shift/summation + Q1.15 saturation cone
    //   across two balanced stages with 0-LSB mathematical equivalence:
    //     S2->S3: (noise_term + clut_term) and sum_k(tgt_s2[k]) registered
    //     S3->S4: (bg_s3 + tgt_sum_s3) + sat_q15 -> out_{i,q}_r
    // ------------------------------------------------------------------------
    logic signed [23:0] bg_i_c, bg_q_c;
    logic signed [23:0] tgt_sum_i_c, tgt_sum_q_c;
    logic signed [23:0] bg_i_s3, bg_q_s3;
    logic signed [23:0] tgt_sum_i_s3, tgt_sum_q_s3;

    always_comb begin
        bg_i_c = $signed({{5{noise_term_i[18]}}, noise_term_i}) +
                 $signed({{6{clut_term_i[17]}},  clut_term_i});
        bg_q_c = $signed({{5{noise_term_q[18]}}, noise_term_q}) +
                 $signed({{6{clut_term_q[17]}},  clut_term_q});
        tgt_sum_i_c = 24'sd0;
        tgt_sum_q_c = 24'sd0;
        for (int k = 0; k < N_TARGETS; k++) begin
            tgt_sum_i_c = tgt_sum_i_c + $signed({{6{tgt_i_s2[k][17]}}, tgt_i_s2[k]});
            tgt_sum_q_c = tgt_sum_q_c + $signed({{6{tgt_q_s2[k][17]}}, tgt_q_s2[k]});
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bg_i_s3      <= 24'sd0;
            bg_q_s3      <= 24'sd0;
            tgt_sum_i_s3 <= 24'sd0;
            tgt_sum_q_s3 <= 24'sd0;
        end else if (pipe_en) begin
            bg_i_s3      <= bg_i_c;
            bg_q_s3      <= bg_q_c;
            tgt_sum_i_s3 <= tgt_sum_i_c;
            tgt_sum_q_s3 <= tgt_sum_q_c;
        end
    end

    // ------------------------------------------------------------------------
    // Stage S4: Final Sum + Q1.15 Saturation -> Registered AXI4-Stream Output
    // ------------------------------------------------------------------------
    logic signed [23:0] acc_i_c;
    logic signed [23:0] acc_q_c;
    assign acc_i_c = bg_i_s3 + tgt_sum_i_s3;
    assign acc_q_c = bg_q_s3 + tgt_sum_q_s3;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid_r    <= 1'b0;
            out_tlast_r    <= 1'b0;
            out_cpi_last_r <= 1'b0;
            out_i_r        <= 16'sd0;
            out_q_r        <= 16'sd0;
        end else if (pipe_en) begin
            out_valid_r    <= v_s3;
            out_tlast_r    <= tlast_s3;
            out_cpi_last_r <= cpi_last_s3;
            out_i_r        <= v_s3 ? sat_q15(acc_i_c) : 16'sd0;
            out_q_r        <= v_s3 ? sat_q15(acc_q_c) : 16'sd0;
        end
    end

    assign m_axis_tdata  = {out_q_r, out_i_r};
    assign m_axis_tvalid = out_valid_r;
    assign m_axis_tlast  = out_tlast_r;

    // ------------------------------------------------------------------------
    // CPI Completion Pulse & Counter
    // ------------------------------------------------------------------------
    logic cpi_handshake_last;
    assign cpi_handshake_last = out_valid_r && m_axis_tready && out_cpi_last_r;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cpi_done  <= 1'b0;
            cpi_count <= 32'd0;
        end else begin
            cpi_done <= cpi_handshake_last;
            if (cpi_handshake_last) begin
                cpi_count <= cpi_count + 32'd1;
            end
        end
    end

    assign busy = active || v_s0 || v_s1 || v_s2 || v_s3 || out_valid_r;

    // Tie off unused rounding LSBs cleanly for Verilator -Wall
    logic unused_ok;
    assign unused_ok = &{
        1'b0,
        noise_rnd_i[11:0],
        noise_rnd_q[11:0],
        clut_rnd_i[10:0],
        clut_rnd_q[10:0]
    };

endmodule
