// ============================================================================
// Module: sv_fft_radix2
// Description:
//   High-Throughput Streaming Radix-2 Decimation-In-Frequency Single-Path Delay
//   Feedback (R2SDF) Pipelined FFT targeting AMD Zynq UltraScale+ XCZU1CG.
//
//   Upgrades over iterative 3-cycle-per-butterfly baseline:
//     - II = 1 streaming throughput (1 complex sample per clock cycle, ~15-30x
//       fewer cycles per frame than iterative 3-cyc/BF + 2-cyc/unload FSM).
//     - 3-DSP Gauss complex multiplier per non-trivial stage using DSP48E2
//       pre-adder (D +/- A) + MREG + PREG pipelining for >250-300 MHz Fmax.
//     - Last two stages (W_4 = {1, -j} and W_2 = {1}) are multiplier-free.
//     - Clean Simple Dual-Port BRAM18E2 inference for delay lines D >= 64 and
//       ping-pong output bit-reversal reorder buffer (eliminates 35k-LUT FF
//       array explosion on N=256).
//     - 2-stage pipelined Hann window front-end (MREG + PREG) with shared
//       quarter-wave Q1.15 cosine ROM.
//     - 4-entry output skid FIFO guarantees 100% backpressure safety under
//       arbitrary out_ready stalls while maintaining 1 sample/cycle drain.
// ============================================================================
`timescale 1ns / 1ps

module sv_fft_radix2 #(
    parameter int N_FFT       = 64,
    parameter int DATA_W      = 16,
    parameter int GUARD_W     = 2,
    parameter bit ENABLE_HANN = 1'b1
) (
    input  logic                     clk,
    input  logic                     rst_n,

    input  logic                     win_en,    // 1 = apply periodic Hann window on input load

    input  logic                     in_valid,
    output logic                     in_ready,
    input  logic signed [DATA_W-1:0] in_i,
    input  logic signed [DATA_W-1:0] in_q,

    output logic                     out_valid,
    input  logic                     out_ready,
    output logic                     out_last,
    output logic [$clog2(N_FFT)-1:0] out_idx,
    output logic signed [DATA_W-1:0] out_i,
    output logic signed [DATA_W-1:0] out_q,

    output logic                     busy
);

    localparam int LOG2_N     = $clog2(N_FFT);
    localparam int INT_W      = DATA_W + GUARD_W; // 18-bit signed internal datapath
    localparam int TW_W       = 16;
    localparam int PROD_W     = (INT_W + 1) + (TW_W + 1); // 19 + 17 = 36-bit signed
    localparam int WIN_PROD_W = DATA_W + TW_W;
    localparam int LUT_STRIDE = 1024 / N_FFT;

    localparam logic signed [INT_W-1:0]  INT_MAX  =  (1 <<< (INT_W - 1)) - 1;
    localparam logic signed [INT_W-1:0]  INT_MIN  = -(1 <<< (INT_W - 1));
    localparam logic signed [DATA_W-1:0] DATA_MAX =  (1 <<< (DATA_W - 1)) - 1;
    localparam logic signed [DATA_W-1:0] DATA_MIN = -(1 <<< (DATA_W - 1));

    // Elaboration-time parameter validation
    initial begin
        if ((N_FFT < 8) || (N_FFT > 1024) || ((N_FFT & (N_FFT - 1)) != 0)) begin
            $fatal(1, "sv_fft_radix2: N_FFT (%0d) must be a power of 2 in [8..1024]", N_FFT);
        end
    end

    // ------------------------------------------------------------------------
    // Quarter-wave cosine ROM: round(32767 * cos(pi/2 * idx / 256)), idx=0..256
    // ------------------------------------------------------------------------
    localparam logic signed [TW_W-1:0] COS_Q15 [0:256] = '{
        16'sd32767, 16'sd32766, 16'sd32765, 16'sd32761, 16'sd32757, 16'sd32752, 16'sd32745, 16'sd32737,
        16'sd32728, 16'sd32717, 16'sd32705, 16'sd32692, 16'sd32678, 16'sd32663, 16'sd32646, 16'sd32628,
        16'sd32609, 16'sd32589, 16'sd32567, 16'sd32545, 16'sd32521, 16'sd32495, 16'sd32469, 16'sd32441,
        16'sd32412, 16'sd32382, 16'sd32351, 16'sd32318, 16'sd32285, 16'sd32250, 16'sd32213, 16'sd32176,
        16'sd32137, 16'sd32098, 16'sd32057, 16'sd32014, 16'sd31971, 16'sd31926, 16'sd31880, 16'sd31833,
        16'sd31785, 16'sd31736, 16'sd31685, 16'sd31633, 16'sd31580, 16'sd31526, 16'sd31470, 16'sd31414,
        16'sd31356, 16'sd31297, 16'sd31237, 16'sd31176, 16'sd31113, 16'sd31050, 16'sd30985, 16'sd30919,
        16'sd30852, 16'sd30783, 16'sd30714, 16'sd30643, 16'sd30571, 16'sd30498, 16'sd30424, 16'sd30349,
        16'sd30273, 16'sd30195, 16'sd30117, 16'sd30037, 16'sd29956, 16'sd29874, 16'sd29791, 16'sd29706,
        16'sd29621, 16'sd29534, 16'sd29447, 16'sd29358, 16'sd29268, 16'sd29177, 16'sd29085, 16'sd28992,
        16'sd28898, 16'sd28803, 16'sd28706, 16'sd28609, 16'sd28510, 16'sd28411, 16'sd28310, 16'sd28208,
        16'sd28105, 16'sd28001, 16'sd27896, 16'sd27790, 16'sd27683, 16'sd27575, 16'sd27466, 16'sd27356,
        16'sd27245, 16'sd27133, 16'sd27019, 16'sd26905, 16'sd26790, 16'sd26674, 16'sd26556, 16'sd26438,
        16'sd26319, 16'sd26198, 16'sd26077, 16'sd25955, 16'sd25832, 16'sd25708, 16'sd25582, 16'sd25456,
        16'sd25329, 16'sd25201, 16'sd25072, 16'sd24942, 16'sd24811, 16'sd24680, 16'sd24547, 16'sd24413,
        16'sd24279, 16'sd24143, 16'sd24007, 16'sd23870, 16'sd23731, 16'sd23592, 16'sd23452, 16'sd23311,
        16'sd23170, 16'sd23027, 16'sd22884, 16'sd22739, 16'sd22594, 16'sd22448, 16'sd22301, 16'sd22154,
        16'sd22005, 16'sd21856, 16'sd21705, 16'sd21554, 16'sd21403, 16'sd21250, 16'sd21096, 16'sd20942,
        16'sd20787, 16'sd20631, 16'sd20475, 16'sd20317, 16'sd20159, 16'sd20000, 16'sd19841, 16'sd19680,
        16'sd19519, 16'sd19357, 16'sd19195, 16'sd19032, 16'sd18868, 16'sd18703, 16'sd18537, 16'sd18371,
        16'sd18204, 16'sd18037, 16'sd17869, 16'sd17700, 16'sd17530, 16'sd17360, 16'sd17189, 16'sd17018,
        16'sd16846, 16'sd16673, 16'sd16499, 16'sd16325, 16'sd16151, 16'sd15976, 16'sd15800, 16'sd15623,
        16'sd15446, 16'sd15269, 16'sd15090, 16'sd14912, 16'sd14732, 16'sd14553, 16'sd14372, 16'sd14191,
        16'sd14010, 16'sd13828, 16'sd13645, 16'sd13462, 16'sd13279, 16'sd13094, 16'sd12910, 16'sd12725,
        16'sd12539, 16'sd12353, 16'sd12167, 16'sd11980, 16'sd11793, 16'sd11605, 16'sd11417, 16'sd11228,
        16'sd11039, 16'sd10849, 16'sd10659, 16'sd10469, 16'sd10278, 16'sd10087, 16'sd 9896, 16'sd 9704,
        16'sd 9512, 16'sd 9319, 16'sd 9126, 16'sd 8933, 16'sd 8739, 16'sd 8545, 16'sd 8351, 16'sd 8157,
        16'sd 7962, 16'sd 7767, 16'sd 7571, 16'sd 7375, 16'sd 7179, 16'sd 6983, 16'sd 6786, 16'sd 6590,
        16'sd 6393, 16'sd 6195, 16'sd 5998, 16'sd 5800, 16'sd 5602, 16'sd 5404, 16'sd 5205, 16'sd 5007,
        16'sd 4808, 16'sd 4609, 16'sd 4410, 16'sd 4210, 16'sd 4011, 16'sd 3811, 16'sd 3612, 16'sd 3412,
        16'sd 3212, 16'sd 3012, 16'sd 2811, 16'sd 2611, 16'sd 2410, 16'sd 2210, 16'sd 2009, 16'sd 1809,
        16'sd 1608, 16'sd 1407, 16'sd 1206, 16'sd 1005, 16'sd  804, 16'sd  603, 16'sd  402, 16'sd  201,
        16'sd    0
    };

    function automatic logic [LOG2_N-1:0] bitrev(input logic [LOG2_N-1:0] x);
        logic [LOG2_N-1:0] r;
        for (int b = 0; b < LOG2_N; b++) begin
            r[LOG2_N - 1 - b] = x[b];
        end
        return r;
    endfunction

    function automatic logic signed [TW_W-1:0] cos_full_q15(input logic [9:0] a);
        logic [8:0] idx;
        if (a < 10'd256) begin
            idx = {1'b0, a[7:0]};
            return COS_Q15[idx];
        end else if (a < 10'd512) begin
            idx = 9'd256 - {1'b0, a[7:0]};
            return -COS_Q15[idx];
        end else if (a < 10'd768) begin
            idx = {1'b0, a[7:0]};
            return -COS_Q15[idx];
        end else begin
            idx = 9'd256 - {1'b0, a[7:0]};
            return COS_Q15[idx];
        end
    endfunction

    function automatic logic signed [TW_W-1:0] sin_half_q15(input logic [8:0] a);
        logic [8:0] idx;
        if (a < 9'd256) begin
            idx = 9'd256 - a;
            return COS_Q15[idx];
        end else begin
            idx = a - 9'd256;
            return COS_Q15[idx];
        end
    endfunction

    function automatic logic signed [INT_W-1:0] sat_int(input logic signed [INT_W+1:0] x);
        logic signed [INT_W+1:0] max_ext;
        logic signed [INT_W+1:0] min_ext;
        max_ext = $signed({{2{INT_MAX[INT_W-1]}}, INT_MAX});
        min_ext = $signed({{2{INT_MIN[INT_W-1]}}, INT_MIN});
        if (x > max_ext) begin
            return INT_MAX;
        end else if (x < min_ext) begin
            return INT_MIN;
        end else begin
            return x[INT_W-1:0];
        end
    endfunction

    function automatic logic signed [DATA_W-1:0] round_sat_out(input logic signed [INT_W-1:0] x);
        logic signed [INT_W:0] rnd;
        logic signed [INT_W:0] shifted;
        logic signed [INT_W:0] max_ext;
        logic signed [INT_W:0] min_ext;
        max_ext = $signed({{(GUARD_W+1){DATA_MAX[DATA_W-1]}}, DATA_MAX});
        min_ext = $signed({{(GUARD_W+1){DATA_MIN[DATA_W-1]}}, DATA_MIN});
        if (GUARD_W > 0) begin
            rnd     = $signed({x[INT_W-1], x}) + $signed((INT_W+1)'(1) <<< (GUARD_W - 1));
            shifted = rnd >>> GUARD_W;
        end else begin
            rnd     = $signed({x[INT_W-1], x});
            shifted = rnd;
        end
        if (shifted > max_ext) begin
            return DATA_MAX;
        end else if (shifted < min_ext) begin
            return DATA_MIN;
        end else begin
            return shifted[DATA_W-1:0];
        end
    endfunction

    // ------------------------------------------------------------------------
    // Pipeline Flow Control & In-Flight Sample Tracking
    //   - Mid-frame: step SDF only when in_valid is asserted (zero bubbles inside frame).
    //   - Between frames (in_cnt == 0): if samples remain in-flight, flush cleanly
    //     at full speed even when in_valid == 0.
    //   - Backpressure: freeze entire SDF cleanly whenever output reorder bank is full.
    // ------------------------------------------------------------------------
    logic [LOG2_N-1:0] in_cnt;
    logic [11:0]       inflight_cnt;
    logic              win_en_latched;

    logic [1:0]        bank_full;
    logic              wr_bank;
    logic [LOG2_N-1:0] wr_idx;

    logic              sdf_out_valid;
    logic signed [INT_W-1:0] sdf_out_i;
    logic signed [INT_W-1:0] sdf_out_q;

    logic              pipe_can_advance;
    logic              sdf_step;
    logic              in_fire;
    logic              wr_fire;

    assign pipe_can_advance = !(sdf_out_valid && bank_full[wr_bank]);
    assign in_ready         = pipe_can_advance;
    assign in_fire          = in_valid && in_ready;
    assign sdf_step         = pipe_can_advance && (in_valid || ((in_cnt == '0) && (inflight_cnt != 12'd0)));
    assign wr_fire          = sdf_step && sdf_out_valid;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            in_cnt         <= '0;
            inflight_cnt   <= 12'd0;
            win_en_latched <= 1'b0;
        end else begin
            if (in_fire) begin
                if (in_cnt == '0) begin
                    win_en_latched <= win_en;
                end
                in_cnt <= in_cnt + LOG2_N'(1);
            end
            case ({in_fire, wr_fire})
                2'b10:   inflight_cnt <= inflight_cnt + 12'd1;
                2'b01:   inflight_cnt <= inflight_cnt - 12'd1;
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // Front-End: 2-Stage Pipelined Periodic Hann Window (2x DSP48E2, MREG+PREG)
    // ------------------------------------------------------------------------
    logic                     stg_vld [0:LOG2_N];
    logic signed [INT_W-1:0]  stg_i   [0:LOG2_N];
    logic signed [INT_W-1:0]  stg_q   [0:LOG2_N];

    generate
        if (ENABLE_HANN) begin : gen_hann
            logic [9:0]                   hann_ang;
            logic signed [TW_W-1:0]       hann_cos;
            logic signed [TW_W:0]         hann_diff;
            logic signed [TW_W-1:0]       hann_w_comb;

            // Stage H0: register input & ROM weight
            logic                         h0_vld, h0_use_win;
            logic signed [DATA_W-1:0]     h0_i, h0_q;
            logic signed [TW_W-1:0]       h0_w;

            // Stage H1: DSP48E2 MREG multiply
            logic                         h1_vld, h1_use_win;
            logic signed [DATA_W-1:0]     h1_i, h1_q;
            logic signed [WIN_PROD_W-1:0] h1_prod_i, h1_prod_q;

            // Stage H2: DSP48E2 PREG round & select
            logic                         h2_vld;
            logic signed [INT_W-1:0]      h2_i, h2_q;

            assign hann_ang    = 10'(int'(in_cnt) * LUT_STRIDE);
            assign hann_cos    = cos_full_q15(hann_ang);
            assign hann_diff   = 17'sd32767 - $signed({hann_cos[TW_W-1], hann_cos});
            assign hann_w_comb = $signed(hann_diff[TW_W:1]);

            logic signed [WIN_PROD_W-1:0] h1_rnd_i, h1_rnd_q;
            assign h1_rnd_i = h1_prod_i + $signed((WIN_PROD_W)'(1) <<< 14);
            assign h1_rnd_q = h1_prod_q + $signed((WIN_PROD_W)'(1) <<< 14);

            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    h0_vld     <= 1'b0;
                    h0_use_win <= 1'b0;
                    h0_i       <= '0;
                    h0_q       <= '0;
                    h0_w       <= '0;
                    h1_vld     <= 1'b0;
                    h1_use_win <= 1'b0;
                    h1_i       <= '0;
                    h1_q       <= '0;
                    h1_prod_i  <= '0;
                    h1_prod_q  <= '0;
                    h2_vld     <= 1'b0;
                    h2_i       <= '0;
                    h2_q       <= '0;
                end else if (sdf_step) begin
                    h0_vld     <= in_fire;
                    h0_use_win <= (in_cnt == '0) ? win_en : win_en_latched;
                    h0_i       <= in_i;
                    h0_q       <= in_q;
                    h0_w       <= hann_w_comb;

                    h1_vld     <= h0_vld;
                    h1_use_win <= h0_use_win;
                    h1_i       <= h0_i;
                    h1_q       <= h0_q;
                    h1_prod_i  <= $signed(h0_i) * $signed(h0_w);
                    h1_prod_q  <= $signed(h0_q) * $signed(h0_w);

                    h2_vld     <= h1_vld;
                    h2_i       <= h1_use_win ? $signed({h1_rnd_i[15 +: DATA_W], {GUARD_W{1'b0}}})
                                             : $signed({h1_i, {GUARD_W{1'b0}}});
                    h2_q       <= h1_use_win ? $signed({h1_rnd_q[15 +: DATA_W], {GUARD_W{1'b0}}})
                                             : $signed({h1_q, {GUARD_W{1'b0}}});
                end
            end

            assign stg_vld[0] = h2_vld;
            assign stg_i[0]   = h2_i;
            assign stg_q[0]   = h2_q;

            logic unused_hann_ok;
            assign unused_hann_ok = &{
                1'b0, hann_diff[0],
                h1_rnd_i[WIN_PROD_W-1], h1_rnd_i[14:0],
                h1_rnd_q[WIN_PROD_W-1], h1_rnd_q[14:0]
            };
        end else begin : gen_no_hann
            assign stg_vld[0] = in_fire;
            assign stg_i[0]   = $signed({in_i, {GUARD_W{1'b0}}});
            assign stg_q[0]   = $signed({in_q, {GUARD_W{1'b0}}});
        end
    endgenerate

    // ------------------------------------------------------------------------
    // LOG2_N Cascaded R2SDF Decimation-In-Frequency Stages
    //   Stage s (s = 0..LOG2_N-1):
    //     - Delay line length D = N_FFT >> (s + 1)
    //     - Bit index b = LOG2_N - 1 - s
    //     - out_cnt[b] == 0: butterfly active -> emit sum, push diff to delay
    //     - out_cnt[b] == 1: pass-through     -> emit diff * W, push in_data to delay
    //     - Stages 0..LOG2_N-3: 3-DSP Gauss complex multiplier (ADREG+MREG+PREG)
    //     - Stage LOG2_N-2:     trivial W_4 = {1, -j} (0 DSPs)
    //     - Stage LOG2_N-1:     trivial W_2 = {1}     (0 DSPs)
    // ------------------------------------------------------------------------
    genvar s;
    generate
        for (s = 0; s < LOG2_N; s++) begin : gen_r2sdf
            localparam int D      = N_FFT >> (s + 1);
            localparam int B_BIT  = LOG2_N - 1 - s;
            localparam int PTR_W  = (D > 1) ? $clog2(D) : 1;

            // Delay line valid tracker (1-bit shift register of length D -> SRL32E)
            logic vld_d;
            if (D == 1) begin : gen_vld1
                logic vld_reg;
                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        vld_reg <= 1'b0;
                    end else if (sdf_step) begin
                        vld_reg <= stg_vld[s];
                    end
                end
                assign vld_d = vld_reg;
            end else begin : gen_vldn
                logic [D-1:0] vld_sr;
                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        vld_sr <= '0;
                    end else if (sdf_step) begin
                        vld_sr <= {vld_sr[D-2:0], stg_vld[s]};
                    end
                end
                assign vld_d = vld_sr[D-1];
            end

            // Output sample counter within N_FFT frame
            logic [LOG2_N-1:0] stg_cnt;
            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    stg_cnt <= '0;
                end else if (sdf_step && vld_d) begin
                    stg_cnt <= stg_cnt + LOG2_N'(1);
                end
            end

            // Butterfly control
            logic bf_active;
            assign bf_active = vld_d && !stg_cnt[B_BIT];

            logic signed [INT_W-1:0] dly_i_out;
            logic signed [INT_W-1:0] dly_q_out;

            // Butterfly add/sub with per-stage >>> 1 rounding & saturation
            logic signed [INT_W+1:0] sum_i_w, sum_q_w, diff_i_w, diff_q_w;
            logic signed [INT_W-1:0] sum_i, sum_q, diff_i, diff_q;

            assign sum_i_w  = ($signed({{2{dly_i_out[INT_W-1]}}, dly_i_out}) + $signed({{2{stg_i[s][INT_W-1]}}, stg_i[s]}) + $signed((INT_W+2)'(1))) >>> 1;
            assign sum_q_w  = ($signed({{2{dly_q_out[INT_W-1]}}, dly_q_out}) + $signed({{2{stg_q[s][INT_W-1]}}, stg_q[s]}) + $signed((INT_W+2)'(1))) >>> 1;
            assign diff_i_w = ($signed({{2{dly_i_out[INT_W-1]}}, dly_i_out}) - $signed({{2{stg_i[s][INT_W-1]}}, stg_i[s]}) + $signed((INT_W+2)'(1))) >>> 1;
            assign diff_q_w = ($signed({{2{dly_q_out[INT_W-1]}}, dly_q_out}) - $signed({{2{stg_q[s][INT_W-1]}}, stg_q[s]}) + $signed((INT_W+2)'(1))) >>> 1;

            assign sum_i  = sat_int(sum_i_w);
            assign sum_q  = sat_int(sum_q_w);
            assign diff_i = sat_int(diff_i_w);
            assign diff_q = sat_int(diff_q_w);

            // Delay line write data: push diff during butterfly, else push incoming sample
            logic signed [INT_W-1:0] dly_wr_i, dly_wr_q;
            assign dly_wr_i = bf_active ? diff_i : stg_i[s];
            assign dly_wr_q = bf_active ? diff_q : stg_q[s];

            // Delay line storage (D=1 reg, D=2..32 LUTRAM/SRL, D>=64 SDP BRAM18E2)
            if (D == 1) begin : gen_dly1
                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        dly_i_out <= '0;
                        dly_q_out <= '0;
                    end else if (sdf_step) begin
                        dly_i_out <= dly_wr_i;
                        dly_q_out <= dly_wr_q;
                    end
                end
            end else if (D >= 64) begin : gen_dly_bram
                (* ram_style = "block" *) logic [2*INT_W-1:0] dly_mem [0:D-1];
                logic [PTR_W-1:0] ptr;
                logic [PTR_W-1:0] rd_ptr;
                logic [2*INT_W-1:0] rd_word;

                assign rd_ptr = ptr + PTR_W'(1); // Always != ptr for D >= 2 (hazard-free SDP BRAM!)

                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        ptr <= '0;
                    end else if (sdf_step) begin
                        ptr <= ptr + PTR_W'(1);
                    end
                end

                // Dedicated reset-free BRAM process for guaranteed RAMB18E2 inference
                always_ff @(posedge clk) begin
                    if (sdf_step) begin
                        dly_mem[ptr] <= {dly_wr_q, dly_wr_i};
                        rd_word      <= dly_mem[rd_ptr];
                    end
                end

                assign dly_i_out = signed'(rd_word[INT_W-1:0]);
                assign dly_q_out = signed'(rd_word[2*INT_W-1:INT_W]);
            end else begin : gen_dly_dist
                (* ram_style = "distributed" *) logic [2*INT_W-1:0] dly_mem [0:D-1];
                logic [PTR_W-1:0] ptr;
                logic [PTR_W-1:0] rd_ptr;
                logic [2*INT_W-1:0] rd_word;

                assign rd_ptr = ptr + PTR_W'(1);

                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        ptr <= '0;
                    end else if (sdf_step) begin
                        ptr <= ptr + PTR_W'(1);
                    end
                end

                always_ff @(posedge clk) begin
                    if (sdf_step) begin
                        dly_mem[ptr] <= {dly_wr_q, dly_wr_i};
                        rd_word      <= dly_mem[rd_ptr];
                    end
                end

                assign dly_i_out = signed'(rd_word[INT_W-1:0]);
                assign dly_q_out = signed'(rd_word[2*INT_W-1:INT_W]);
            end

            // Twiddle Stage
            if (s == LOG2_N - 1) begin : gen_tw_trivial1
                // Last stage (D=1): W_2^0 = 1 -> zero multipliers, 1 pipeline reg
                logic                    o_vld;
                logic signed [INT_W-1:0] o_i, o_q;

                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        o_vld <= 1'b0;
                        o_i   <= '0;
                        o_q   <= '0;
                    end else if (sdf_step) begin
                        o_vld <= vld_d;
                        o_i   <= bf_active ? sum_i : dly_i_out;
                        o_q   <= bf_active ? sum_q : dly_q_out;
                    end
                end

                assign stg_vld[s+1] = o_vld;
                assign stg_i[s+1]   = o_i;
                assign stg_q[s+1]   = o_q;
            end else if (s == LOG2_N - 2) begin : gen_tw_trivial4
                // Penultimate stage (D=2): W_4^0 = 1, W_4^1 = -j -> (i, q)*(-j) = (q, -i)
                logic                    o_vld;
                logic signed [INT_W-1:0] o_i, o_q;
                logic signed [INT_W+1:0] neg_dly_i;
                assign neg_dly_i = -$signed({{2{dly_i_out[INT_W-1]}}, dly_i_out});

                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        o_vld <= 1'b0;
                        o_i   <= '0;
                        o_q   <= '0;
                    end else if (sdf_step) begin
                        o_vld <= vld_d;
                        if (bf_active) begin
                            o_i <= sum_i;
                            o_q <= sum_q;
                        end else if (stg_cnt[0]) begin
                            o_i <= dly_q_out;
                            o_q <= sat_int(neg_dly_i);
                        end else begin
                            o_i <= dly_i_out;
                            o_q <= dly_q_out;
                        end
                    end
                end

                assign stg_vld[s+1] = o_vld;
                assign stg_i[s+1]   = o_i;
                assign stg_q[s+1]   = o_q;
            end else begin : gen_tw_gauss3dsp
                // Non-trivial stages (s <= LOG2_N - 3):
                //   3-DSP Gauss complex multiplier (ADREG -> MREG -> PREG, 3 cycles):
                //     p1 = (d_i + d_q) * w_r
                //     p2 = d_q * (w_r + w_i)
                //     p3 = d_i * (w_i - w_r)
                //     Re = p1 - p2,  Im = p1 + p3
                localparam int TW_STRIDE = LUT_STRIDE << s;

                logic [B_BIT-1:0]        tw_k_sub;
                logic [8:0]              tw_ang;
                logic signed [TW_W-1:0]  tw_r_c, tw_i_c;

                assign tw_k_sub = stg_cnt[B_BIT-1:0];
                assign tw_ang   = 9'(int'(tw_k_sub) * TW_STRIDE);
                assign tw_r_c   = cos_full_q15({1'b0, tw_ang});
                assign tw_i_c   = -sin_half_q15(tw_ang);

                // Stage M0: Pre-adder + ROM register (packs into DSP48E2 ADREG/BREG)
                logic                    m0_vld, m0_is_diff;
                logic signed [INT_W-1:0] m0_sum_i, m0_sum_q;
                logic signed [INT_W:0]   m0_s1;
                logic signed [INT_W-1:0] m0_di, m0_dq;
                logic signed [TW_W-1:0]  m0_wr;
                logic signed [TW_W:0]    m0_s2, m0_s3;

                // Stage M1: 3x DSP48E2 MREG products
                logic                    m1_vld, m1_is_diff;
                logic signed [INT_W-1:0] m1_sum_i, m1_sum_q;
                logic signed [PROD_W-1:0] m1_p1, m1_p2, m1_p3;

                // Stage M2: Post-adder + round + mux (PREG)
                logic                    m2_vld;
                logic signed [INT_W-1:0] m2_i, m2_q;

                logic signed [PROD_W:0]  re_wide, im_wide;
                assign re_wide = $signed({m1_p1[PROD_W-1], m1_p1}) - $signed({m1_p2[PROD_W-1], m1_p2}) + $signed((PROD_W+1)'(1) <<< 14);
                assign im_wide = $signed({m1_p1[PROD_W-1], m1_p1}) + $signed({m1_p3[PROD_W-1], m1_p3}) + $signed((PROD_W+1)'(1) <<< 14);

                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        m0_vld     <= 1'b0;
                        m0_is_diff <= 1'b0;
                        m0_sum_i   <= '0;
                        m0_sum_q   <= '0;
                        m0_s1      <= '0;
                        m0_di      <= '0;
                        m0_dq      <= '0;
                        m0_wr      <= '0;
                        m0_s2      <= '0;
                        m0_s3      <= '0;
                        m1_vld     <= 1'b0;
                        m1_is_diff <= 1'b0;
                        m1_sum_i   <= '0;
                        m1_sum_q   <= '0;
                        m1_p1      <= '0;
                        m1_p2      <= '0;
                        m1_p3      <= '0;
                        m2_vld     <= 1'b0;
                        m2_i       <= '0;
                        m2_q       <= '0;
                    end else if (sdf_step) begin
                        // M0
                        m0_vld     <= vld_d;
                        m0_is_diff <= !bf_active;
                        m0_sum_i   <= sum_i;
                        m0_sum_q   <= sum_q;
                        m0_s1      <= $signed({dly_i_out[INT_W-1], dly_i_out}) + $signed({dly_q_out[INT_W-1], dly_q_out});
                        m0_di      <= dly_i_out;
                        m0_dq      <= dly_q_out;
                        m0_wr      <= tw_r_c;
                        m0_s2      <= $signed({tw_r_c[TW_W-1], tw_r_c}) + $signed({tw_i_c[TW_W-1], tw_i_c});
                        m0_s3      <= $signed({tw_i_c[TW_W-1], tw_i_c}) - $signed({tw_r_c[TW_W-1], tw_r_c});

                        // M1 (3x 19x17 signed multiplies -> 3x DSP48E2!)
                        m1_vld     <= m0_vld;
                        m1_is_diff <= m0_is_diff;
                        m1_sum_i   <= m0_sum_i;
                        m1_sum_q   <= m0_sum_q;
                        m1_p1      <= $signed(m0_s1) * $signed({m0_wr[TW_W-1], m0_wr});
                        m1_p2      <= $signed({m0_dq[INT_W-1], m0_dq}) * $signed(m0_s2);
                        m1_p3      <= $signed({m0_di[INT_W-1], m0_di}) * $signed(m0_s3);

                        // M2
                        m2_vld     <= m1_vld;
                        m2_i       <= m1_is_diff ? re_wide[15 +: INT_W] : m1_sum_i;
                        m2_q       <= m1_is_diff ? im_wide[15 +: INT_W] : m1_sum_q;
                    end
                end

                assign stg_vld[s+1] = m2_vld;
                assign stg_i[s+1]   = m2_i;
                assign stg_q[s+1]   = m2_q;

                logic unused_tw_ok;
                assign unused_tw_ok = &{
                    1'b0,
                    re_wide[PROD_W:15+INT_W], re_wide[14:0],
                    im_wide[PROD_W:15+INT_W], im_wide[14:0]
                };
            end
        end
    endgenerate

    assign sdf_out_valid = stg_vld[LOG2_N];
    assign sdf_out_i     = stg_i[LOG2_N];
    assign sdf_out_q     = stg_q[LOG2_N];

    // ------------------------------------------------------------------------
    // Ping-Pong Output Bit-Reversal Reorder BRAM + 4-Entry Output Skid FIFO
    //   - Reorders DIF bit-reversed outputs into natural order out_idx = 0..N-1.
    //   - 2 x N_FFT x 32b = 1x RAMB18E2 (N<=256) or 1x RAMB36E2 (N=512..1024).
    //   - Drains at full II = 1 (1 sample/cycle) with zero-loss backpressure.
    // ------------------------------------------------------------------------
    localparam int REORD_DEPTH = 2 * N_FFT;
    localparam int REORD_AW    = LOG2_N + 1;

    (* ram_style = "block" *) logic [2*DATA_W-1:0] reorder_mem [0:REORD_DEPTH-1];

    logic signed [DATA_W-1:0] wr_i_q15, wr_q_q15;
    assign wr_i_q15 = round_sat_out(sdf_out_i);
    assign wr_q_q15 = round_sat_out(sdf_out_q);

    logic [REORD_AW-1:0] reord_wr_addr;
    assign reord_wr_addr = {wr_bank, bitrev(wr_idx)};

    logic                rd_bank;
    logic [LOG2_N-1:0]   rd_idx;
    logic [REORD_AW-1:0] reord_rd_addr;
    assign reord_rd_addr = {rd_bank, rd_idx};

    // 4-entry output FIFO for 1-cycle BRAM read absorption
    logic [2*DATA_W-1:0] fifo_data [0:3];
    logic [LOG2_N-1:0]   fifo_idx  [0:3];
    logic                fifo_last [0:3];
    logic [1:0]          fifo_wptr, fifo_rptr;
    logic [2:0]          fifo_cnt;

    logic                rd_vld_d1;
    logic [LOG2_N-1:0]   rd_idx_d1;
    logic                rd_last_d1;
    logic [2*DATA_W-1:0] reord_rd_word;

    logic                rd_issue;
    logic                fifo_pop;
    logic [2:0]          fifo_occ_plus_inflight;

    assign fifo_pop               = (fifo_cnt != 3'd0) && out_ready;
    assign fifo_occ_plus_inflight = fifo_cnt + {2'b00, rd_vld_d1};
    assign rd_issue               = bank_full[rd_bank] && (fifo_occ_plus_inflight < 3'd3);

    // Reset-free SDP BRAM write & read process
    always_ff @(posedge clk) begin
        if (wr_fire) begin
            reorder_mem[reord_wr_addr] <= {wr_q_q15, wr_i_q15};
        end
        if (rd_issue) begin
            reord_rd_word <= reorder_mem[reord_rd_addr];
        end
    end

    // Bank flags, write/read indices, and 4-entry output FIFO control
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            bank_full  <= 2'b00;
            wr_bank    <= 1'b0;
            wr_idx     <= '0;
            rd_bank    <= 1'b0;
            rd_idx     <= '0;
            rd_vld_d1  <= 1'b0;
            rd_idx_d1  <= '0;
            rd_last_d1 <= 1'b0;
            fifo_wptr  <= 2'd0;
            fifo_rptr  <= 2'd0;
            fifo_cnt   <= 3'd0;
            for (int k = 0; k < 4; k++) begin
                fifo_data[k] <= '0;
                fifo_idx[k]  <= '0;
                fifo_last[k] <= 1'b0;
            end
        end else begin
            // Write side
            if (wr_fire) begin
                if (wr_idx == LOG2_N'(N_FFT - 1)) begin
                    wr_idx             <= '0;
                    bank_full[wr_bank] <= 1'b1;
                    wr_bank            <= ~wr_bank;
                end else begin
                    wr_idx <= wr_idx + LOG2_N'(1);
                end
            end

            // Read issue side
            rd_vld_d1  <= rd_issue;
            rd_idx_d1  <= rd_idx;
            rd_last_d1 <= (rd_idx == LOG2_N'(N_FFT - 1));
            if (rd_issue) begin
                if (rd_idx == LOG2_N'(N_FFT - 1)) begin
                    rd_idx             <= '0;
                    bank_full[rd_bank] <= 1'b0;
                    rd_bank            <= ~rd_bank;
                end else begin
                    rd_idx <= rd_idx + LOG2_N'(1);
                end
            end

            // Output FIFO push/pop
            if (rd_vld_d1) begin
                fifo_data[fifo_wptr] <= reord_rd_word;
                fifo_idx[fifo_wptr]  <= rd_idx_d1;
                fifo_last[fifo_wptr] <= rd_last_d1;
                fifo_wptr            <= fifo_wptr + 2'd1;
            end
            if (fifo_pop) begin
                fifo_rptr <= fifo_rptr + 2'd1;
            end
            case ({rd_vld_d1, fifo_pop})
                2'b10:   fifo_cnt <= fifo_cnt + 3'd1;
                2'b01:   fifo_cnt <= fifo_cnt - 3'd1;
                default: ;
            endcase
        end
    end

    assign out_valid = (fifo_cnt != 3'd0);
    assign out_last  = fifo_last[fifo_rptr];
    assign out_idx   = fifo_idx[fifo_rptr];
    assign out_i     = signed'(fifo_data[fifo_rptr][DATA_W-1:0]);
    assign out_q     = signed'(fifo_data[fifo_rptr][2*DATA_W-1:DATA_W]);
    assign busy      = (in_cnt != '0) || (inflight_cnt != 12'd0) || (bank_full != 2'b00) ||
                       rd_vld_d1 || (fifo_cnt != 3'd0);

endmodule
