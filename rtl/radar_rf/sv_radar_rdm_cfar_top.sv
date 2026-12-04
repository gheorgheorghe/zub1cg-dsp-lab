// ============================================================================
// Module: sv_radar_rdm_cfar_top
// Description:
//   ZUBoard 1CG Stage 2 Pulse-Doppler Radar RDM + 2D CA-CFAR RTL Top-Level.
//
//   End-to-end streaming II = 1 pipeline:
//     AXI4-Stream Baseband I/Q (Q1.15)
//       -> Streaming R2SDF Range FFT (sv_fft_radix2, N_FFT = N_RANGE)
//       -> Ping-Pong BRAM Corner-Turn (sv_bram_corner_turn, 2 x M x N)
//       -> Optional II = 1 3-Pulse Binomial MTI Canceller (0 BRAM, 0 DSP)
//       -> Streaming R2SDF Doppler FFT (sv_fft_radix2, N_FFT = M_PULSES)
//       -> 2-Stage Pipelined Mag^2 Power Stage (I^2 + Q^2, 2x DSP48E2 MREG+PREG)
//       -> BRAM Line-Buffered O(1) 2D CA-CFAR + 3x3 NMS (sv_ca_cfar_2d)
//       -> Detection Stream (ready for ZU1CG INT8 Hybrid-KalmanNet tracker)
// ============================================================================
`timescale 1ns / 1ps

module sv_radar_rdm_cfar_top #(
    parameter int N_RANGE  = 64,
    parameter int M_PULSES = 32,
    parameter int DATA_W   = 16,
    parameter int GUARD_W  = 2,
    parameter int G_R      = 1,
    parameter int G_D      = 1,
    parameter int T_R      = 3,
    parameter int T_D      = 2
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Runtime configuration
    input  logic                        win_range_en,
    input  logic                        win_doppler_en,
    input  logic                        mti_en,         // 1 = pre-FFT 3-pulse binomial MTI canceller
    input  logic [15:0]                 cfar_alpha_q8,  // Unsigned Q8.8 threshold factor
    input  logic                        cfar_nms_en,    // 1 = 3x3 local maximum filter
    input  logic [1:0]                  cfar_mode,      // 0=CA, 1=GO, 2=SO, 3=OS-MED

    // AXI4-Stream baseband I/Q input: s_axis_tdata = {Q[15:0], I[15:0]}
    input  logic [2*DATA_W-1:0]         s_axis_tdata,
    input  logic                        s_axis_tvalid,
    output logic                        s_axis_tready,
    input  logic                        s_axis_tlast,

    // RDM complex + power tap stream (column-major: range bin r, doppler bin d)
    output logic                        rdm_valid,
    output logic [$clog2(N_RANGE)-1:0]  rdm_range_bin,
    output logic [$clog2(M_PULSES)-1:0] rdm_doppler_bin,
    output logic signed [DATA_W-1:0]    rdm_i,
    output logic signed [DATA_W-1:0]    rdm_q,
    output logic [31:0]                 rdm_power,

    // 2D CA-CFAR detection output stream (ready for INT8 neural tracker)
    output logic                        det_valid,
    output logic [$clog2(N_RANGE)-1:0]  det_range_bin,
    output logic [$clog2(M_PULSES)-1:0] det_doppler_bin,
    output logic [31:0]                 det_cut_power,
    output logic [31:0]                 det_noise_est,

    // Pipeline status & telemetry counters
    output logic                        cpi_done,
    output logic [31:0]                 cpi_count,
    output logic [15:0]                 det_count,
    output logic                        busy
);

    localparam int R_W = $clog2(N_RANGE);
    localparam int D_W = $clog2(M_PULSES);

    // Unpack AXI4-Stream I/Q
    logic signed [DATA_W-1:0] s_in_i;
    logic signed [DATA_W-1:0] s_in_q;
    assign s_in_i = signed'(s_axis_tdata[DATA_W-1:0]);
    assign s_in_q = signed'(s_axis_tdata[2*DATA_W-1:DATA_W]);

    // ------------------------------------------------------------------------
    // Stage 1: Range FFT (fast-time axis, N_RANGE points, II = 1 R2SDF)
    // ------------------------------------------------------------------------
    logic                     rfft_out_valid;
    logic                     rfft_out_ready;
    logic                     rfft_out_last;
    logic [R_W-1:0]           rfft_out_idx;
    logic signed [DATA_W-1:0] rfft_out_i;
    logic signed [DATA_W-1:0] rfft_out_q;
    logic                     rfft_busy;

    sv_fft_radix2 #(
        .N_FFT       (N_RANGE),
        .DATA_W      (DATA_W),
        .GUARD_W     (GUARD_W),
        .ENABLE_HANN (1'b1)
    ) u_range_fft (
        .clk       (clk),
        .rst_n     (rst_n),
        .win_en    (win_range_en),
        .in_valid  (s_axis_tvalid),
        .in_ready  (s_axis_tready),
        .in_i      (s_in_i),
        .in_q      (s_in_q),
        .out_valid (rfft_out_valid),
        .out_ready (rfft_out_ready),
        .out_last  (rfft_out_last),
        .out_idx   (rfft_out_idx),
        .out_i     (rfft_out_i),
        .out_q     (rfft_out_q),
        .busy      (rfft_busy)
    );

    // ------------------------------------------------------------------------
    // Stage 2: Ping-Pong BRAM Corner-Turn (2 x M_PULSES x N_RANGE)
    // ------------------------------------------------------------------------
    logic                     ct_out_valid;
    logic                     ct_out_ready;
    logic                     ct_out_last;
    logic [R_W-1:0]           ct_out_range_idx;
    logic [D_W-1:0]           ct_out_pulse_idx;
    logic signed [DATA_W-1:0] ct_out_i;
    logic signed [DATA_W-1:0] ct_out_q;
    logic                     ct_frame_done;
    logic                     ct_busy;

    sv_bram_corner_turn #(
        .M_PULSES (M_PULSES),
        .N_RANGE  (N_RANGE),
        .DATA_W   (DATA_W)
    ) u_corner_turn (
        .clk           (clk),
        .rst_n         (rst_n),
        .in_valid      (rfft_out_valid),
        .in_ready      (rfft_out_ready),
        .in_last       (rfft_out_last),
        .in_i          (rfft_out_i),
        .in_q          (rfft_out_q),
        .out_valid     (ct_out_valid),
        .out_ready     (ct_out_ready),
        .out_last      (ct_out_last),
        .out_range_idx (ct_out_range_idx),
        .out_pulse_idx (ct_out_pulse_idx),
        .out_i         (ct_out_i),
        .out_q         (ct_out_q),
        .frame_done    (ct_frame_done),
        .busy          (ct_busy)
    );

    // ------------------------------------------------------------------------
    // Stage 2.5: Optional II = 1 Pre-FFT 3-Pulse Binomial MTI Canceller
    //   y[0] = 0, y[1] = 0 (zero startup transient on stationary clutter),
    //   y[m] = sat16((x[m] - 2*x[m-1] + x[m-2] + 2) >>> 2) for m >= 2.
    //   Cost: 0 BRAM, 0 DSP48E2 (only 2 scalar I/Q delay regs + 1 output reg).
    //   When mti_en == 0, pure zero-latency bypass preserves exact 0-LSB parity.
    // ------------------------------------------------------------------------
    localparam int MTI_W = DATA_W + 3;
    localparam logic signed [MTI_W-1:0] MTI_RND_BIAS = MTI_W'(2);
    localparam logic signed [MTI_W-1:0] MTI_MAX_OUT  = MTI_W'((1 << (DATA_W - 1)) - 1);
    localparam logic signed [MTI_W-1:0] MTI_MIN_OUT  = -MTI_W'(1 << (DATA_W - 1));
    localparam logic signed [DATA_W-1:0] DATA_MAX_S  = {1'b0, {(DATA_W-1){1'b1}}};
    localparam logic signed [DATA_W-1:0] DATA_MIN_S  = {1'b1, {(DATA_W-1){1'b0}}};

    logic                     dfft_in_valid;
    logic                     dfft_in_ready;
    logic signed [DATA_W-1:0] dfft_in_i;
    logic signed [DATA_W-1:0] dfft_in_q;

    logic                     mti_out_valid;
    logic signed [DATA_W-1:0] mti_out_i;
    logic signed [DATA_W-1:0] mti_out_q;
    logic signed [DATA_W-1:0] mti_prev1_i;
    logic signed [DATA_W-1:0] mti_prev1_q;
    logic signed [DATA_W-1:0] mti_prev2_i;
    logic signed [DATA_W-1:0] mti_prev2_q;

    logic                     mti_pipe_en;
    logic signed [MTI_W-1:0]  mti_diff_i, mti_diff_q;
    logic signed [MTI_W-1:0]  mti_rnd_i,  mti_rnd_q;

    assign mti_pipe_en = !mti_out_valid || dfft_in_ready;
    assign mti_diff_i  = $signed({{3{ct_out_i[DATA_W-1]}}, ct_out_i})
                       - $signed({{2{mti_prev1_i[DATA_W-1]}}, mti_prev1_i, 1'b0})
                       + $signed({{3{mti_prev2_i[DATA_W-1]}}, mti_prev2_i});
    assign mti_diff_q  = $signed({{3{ct_out_q[DATA_W-1]}}, ct_out_q})
                       - $signed({{2{mti_prev1_q[DATA_W-1]}}, mti_prev1_q, 1'b0})
                       + $signed({{3{mti_prev2_q[DATA_W-1]}}, mti_prev2_q});
    assign mti_rnd_i   = (mti_diff_i + MTI_RND_BIAS) >>> 2;
    assign mti_rnd_q   = (mti_diff_q + MTI_RND_BIAS) >>> 2;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mti_out_valid <= 1'b0;
            mti_out_i     <= '0;
            mti_out_q     <= '0;
            mti_prev1_i   <= '0;
            mti_prev1_q   <= '0;
            mti_prev2_i   <= '0;
            mti_prev2_q   <= '0;
        end else if (!mti_en) begin
            mti_out_valid <= 1'b0;
            mti_out_i     <= '0;
            mti_out_q     <= '0;
            mti_prev1_i   <= '0;
            mti_prev1_q   <= '0;
            mti_prev2_i   <= '0;
            mti_prev2_q   <= '0;
        end else if (mti_pipe_en) begin
            mti_out_valid <= ct_out_valid;
            if (ct_out_valid) begin
                mti_prev2_i <= mti_prev1_i;
                mti_prev2_q <= mti_prev1_q;
                mti_prev1_i <= ct_out_i;
                mti_prev1_q <= ct_out_q;
                if (ct_out_pulse_idx < D_W'(2)) begin
                    mti_out_i <= '0;
                    mti_out_q <= '0;
                end else begin
                    if (mti_rnd_i > MTI_MAX_OUT) begin
                        mti_out_i <= DATA_MAX_S;
                    end else if (mti_rnd_i < MTI_MIN_OUT) begin
                        mti_out_i <= DATA_MIN_S;
                    end else begin
                        mti_out_i <= mti_rnd_i[DATA_W-1:0];
                    end

                    if (mti_rnd_q > MTI_MAX_OUT) begin
                        mti_out_q <= DATA_MAX_S;
                    end else if (mti_rnd_q < MTI_MIN_OUT) begin
                        mti_out_q <= DATA_MIN_S;
                    end else begin
                        mti_out_q <= mti_rnd_q[DATA_W-1:0];
                    end
                end
            end
        end
    end

    assign ct_out_ready  = mti_en ? mti_pipe_en   : dfft_in_ready;
    assign dfft_in_valid = mti_en ? mti_out_valid : ct_out_valid;
    assign dfft_in_i     = mti_en ? mti_out_i     : ct_out_i;
    assign dfft_in_q     = mti_en ? mti_out_q     : ct_out_q;

    // ------------------------------------------------------------------------
    // Stage 3: Doppler FFT (slow-time axis, M_PULSES points, II = 1 R2SDF)
    // ------------------------------------------------------------------------
    logic                     dfft_out_valid;
    logic                     dfft_out_ready;
    logic                     dfft_out_last;
    logic [D_W-1:0]           dfft_out_idx;
    logic signed [DATA_W-1:0] dfft_out_i;
    logic signed [DATA_W-1:0] dfft_out_q;
    logic                     dfft_busy;

    sv_fft_radix2 #(
        .N_FFT       (M_PULSES),
        .DATA_W      (DATA_W),
        .GUARD_W     (GUARD_W),
        .ENABLE_HANN (1'b1)
    ) u_doppler_fft (
        .clk       (clk),
        .rst_n     (rst_n),
        .win_en    (win_doppler_en),
        .in_valid  (dfft_in_valid),
        .in_ready  (dfft_in_ready),
        .in_i      (dfft_in_i),
        .in_q      (dfft_in_q),
        .out_valid (dfft_out_valid),
        .out_ready (dfft_out_ready),
        .out_last  (dfft_out_last),
        .out_idx   (dfft_out_idx),
        .out_i     (dfft_out_i),
        .out_q     (dfft_out_q),
        .busy      (dfft_busy)
    );

    // ------------------------------------------------------------------------
    // Stage 4: 2-Stage Pipelined Mag^2 Power Stage (2x DSP48E2: MREG + PREG)
    //   Stage 4a (MREG): sq_i_r <= dfft_i^2, sq_q_r <= dfft_q^2
    //   Stage 4b (PREG): mag_pow_reg <= sq_i_r + sq_q_r
    // ------------------------------------------------------------------------
    logic                     cfar_in_ready;
    logic                     mag_pipe_en;
    logic [R_W-1:0]           dopp_range_cnt;

    logic                     m1_valid;
    logic [R_W-1:0]           m1_range;
    logic [D_W-1:0]           m1_doppler;
    logic signed [DATA_W-1:0] m1_i, m1_q;
    logic signed [31:0]       m1_sq_i, m1_sq_q;

    logic                     mag_valid;
    logic [R_W-1:0]           mag_range_reg;
    logic [D_W-1:0]           mag_doppler_reg;
    logic signed [DATA_W-1:0] mag_i_reg;
    logic signed [DATA_W-1:0] mag_q_reg;
    logic [31:0]              mag_pow_reg;

    assign mag_pipe_en    = !mag_valid || cfar_in_ready;
    assign dfft_out_ready = mag_pipe_en;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dopp_range_cnt  <= '0;
            m1_valid        <= 1'b0;
            m1_range        <= '0;
            m1_doppler      <= '0;
            m1_i            <= '0;
            m1_q            <= '0;
            m1_sq_i         <= '0;
            m1_sq_q         <= '0;
            mag_valid       <= 1'b0;
            mag_range_reg   <= '0;
            mag_doppler_reg <= '0;
            mag_i_reg       <= '0;
            mag_q_reg       <= '0;
            mag_pow_reg     <= '0;
        end else if (mag_pipe_en) begin
            // Stage 4a: MREG squaring
            m1_valid <= dfft_out_valid;
            if (dfft_out_valid) begin
                m1_range   <= dopp_range_cnt;
                m1_doppler <= dfft_out_idx;
                m1_i       <= dfft_out_i;
                m1_q       <= dfft_out_q;
                m1_sq_i    <= $signed(dfft_out_i) * $signed(dfft_out_i);
                m1_sq_q    <= $signed(dfft_out_q) * $signed(dfft_out_q);
                if (dfft_out_last) begin
                    if (dopp_range_cnt == R_W'(N_RANGE - 1)) begin
                        dopp_range_cnt <= '0;
                    end else begin
                        dopp_range_cnt <= dopp_range_cnt + R_W'(1);
                    end
                end
            end

            // Stage 4b: PREG accumulate I^2 + Q^2
            mag_valid <= m1_valid;
            if (m1_valid) begin
                mag_range_reg   <= m1_range;
                mag_doppler_reg <= m1_doppler;
                mag_i_reg       <= m1_i;
                mag_q_reg       <= m1_q;
                mag_pow_reg     <= unsigned'(m1_sq_i) + unsigned'(m1_sq_q);
            end
        end
    end

    // RDM tap fires cleanly on every accepted (range, doppler) cell
    assign rdm_valid       = mag_valid && cfar_in_ready;
    assign rdm_range_bin   = mag_range_reg;
    assign rdm_doppler_bin = mag_doppler_reg;
    assign rdm_i           = mag_i_reg;
    assign rdm_q           = mag_q_reg;
    assign rdm_power       = mag_pow_reg;

    // ------------------------------------------------------------------------
    // Stage 5: BRAM Line-Buffered O(1) Streaming 2D CA-CFAR Detector
    // ------------------------------------------------------------------------
    logic cfar_frame_done;
    logic cfar_busy;

    sv_ca_cfar_2d #(
        .N_RANGE  (N_RANGE),
        .M_PULSES (M_PULSES),
        .G_R      (G_R),
        .G_D      (G_D),
        .T_R      (T_R),
        .T_D      (T_D),
        .POW_W    (32)
    ) u_ca_cfar_2d (
        .clk             (clk),
        .rst_n           (rst_n),
        .alpha_q8        (cfar_alpha_q8),
        .nms_en          (cfar_nms_en),
        .cfar_mode       (cfar_mode),
        .in_valid        (mag_valid),
        .in_ready        (cfar_in_ready),
        .in_range_idx    (mag_range_reg),
        .in_doppler_idx  (mag_doppler_reg),
        .in_power        (mag_pow_reg),
        .det_valid       (det_valid),
        .det_range_bin   (det_range_bin),
        .det_doppler_bin (det_doppler_bin),
        .det_cut_power   (det_cut_power),
        .det_noise_est   (det_noise_est),
        .frame_done      (cfar_frame_done),
        .busy            (cfar_busy)
    );

    // ------------------------------------------------------------------------
    // Status Counters (CPI counter & per-CPI detection counter)
    // ------------------------------------------------------------------------
    logic [15:0] det_running_cnt;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            cpi_done        <= 1'b0;
            cpi_count       <= '0;
            det_count       <= '0;
            det_running_cnt <= '0;
        end else begin
            cpi_done <= cfar_frame_done;
            if (cfar_frame_done) begin
                cpi_count       <= cpi_count + 32'd1;
                det_count       <= det_running_cnt + (det_valid ? 16'd1 : 16'd0);
                det_running_cnt <= '0;
            end else if (det_valid) begin
                det_running_cnt <= det_running_cnt + 16'd1;
            end
        end
    end

    assign busy = rfft_busy || ct_busy || (mti_en && mti_out_valid) || dfft_busy || m1_valid || mag_valid || cfar_busy;

    // Tie off unused diagnostic taps cleanly for -Wall lint
    logic unused_ok;
    assign unused_ok = &{
        1'b0,
        s_axis_tlast,
        rfft_out_idx,
        ct_out_last,
        ct_out_range_idx,
        ct_frame_done
    };

endmodule
