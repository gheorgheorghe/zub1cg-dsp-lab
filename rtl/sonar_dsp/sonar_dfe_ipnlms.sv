// =============================================================================
// sonar_dfe_ipnlms.sv
// Stage 4: Time-Multiplexed Sparse IPNLMS Decision-Feedback Equalizer + PLL
//
// Target: Avnet ZUBoard 1CG (AMD Zynq UltraScale+ XCZU1CG, 100 MHz pl_clk0)
//
// Features:
//   - N_FF-tap Feedforward Filter (FFE, default 15, Q3.13 weights)
//   - N_FB-tap Sparse Feedback Filter (FBF, default 128 power-of-2 ring buffer
//     covering 64 ms @ 2 ksym/s; sequential clear state avoids large FF muxing)
//   - Hardware-friendly IPNLMS proportionate update (power-of-2 L1 scaling,
//     zero hardware dividers) exploiting shallow-water eigenray sparsity.
//   - Embedded 2nd-order carrier-tracking PLL using sv_nco_cordic (USE_LUT_DSP=1)
//     to track residual wideband Doppler phase rotation.
//
// AXI4-Stream packing: tdata[31:0] = { Q_q15[15:0], I_q15[15:0] }
// =============================================================================

`timescale 1ns/1ps

module sonar_dfe_ipnlms #(
    parameter int N_FF     = 15,
    parameter int N_FB     = 128, // Power of 2 for zero-cost ring addressing
    parameter logic signed [15:0] QPSK_LVL = 16'sd11585 // 0.5 / sqrt(2) in Q1.15
) (
    input  logic               clk,
    input  logic               rst_n,

    // Runtime control
    input  logic               dfe_enable,     // 1 = equalize, 0 = bypass
    input  logic               train_en,       // 1 = use s_train_tdata, 0 = decision-directed
    input  logic [31:0]        s_train_tdata,  // Training reference {Q_q15, I_q15}
    input  logic               weights_clear,  // Pulse to reset weights & PLL

    // AXI4-Stream received baseband symbol {Q_q15, I_q15}
    input  logic [31:0]        s_axis_tdata,
    input  logic               s_axis_tvalid,
    output logic               s_axis_tready,
    input  logic               s_axis_tlast,

    // AXI4-Stream equalized baseband symbol {Q_q15, I_q15}
    output logic [31:0]        m_axis_tdata,
    output logic               m_axis_tvalid,
    input  logic               m_axis_tready,
    output logic               m_axis_tlast,

    // Telemetry
    output logic signed [31:0] pll_freq_out,
    output logic [31:0]        err_sq_out
);

    localparam int CURSOR = N_FF / 2;
    localparam int FF_W   = $clog2(N_FF + 1);
    localparam int FB_W   = $clog2(N_FB);

    // -------------------------------------------------------------------------
    // Weight & Circular Delay-Line Storage
    //   Weights in Q3.13 (1.0 = 8192, range [-4.0, +4.0))
    //   Data in Q1.15 (1.0 = 32768)
    // -------------------------------------------------------------------------
    logic signed [15:0] u_ff_re [0:N_FF-1];
    logic signed [15:0] u_ff_im [0:N_FF-1];
    logic signed [15:0] w_ff_re [0:N_FF-1];
    logic signed [15:0] w_ff_im [0:N_FF-1];

    logic signed [15:0] d_fb_re [0:N_FB-1];
    logic signed [15:0] d_fb_im [0:N_FB-1];
    logic signed [15:0] w_fb_re [0:N_FB-1];
    logic signed [15:0] w_fb_im [0:N_FB-1];

    logic [FB_W-1:0] fb_wr_ptr;
    logic [FB_W-1:0] fb_idx;
    logic [FB_W-1:0] fb_hist_addr;
    assign fb_hist_addr = fb_wr_ptr - fb_idx - FB_W'(1);

    // -------------------------------------------------------------------------
    // Shared sv_nco_cordic for Embedded 2nd-Order PLL De-Rotation
    // -------------------------------------------------------------------------
    logic               nco_en;
    logic [31:0]        pll_phase;
    logic signed [31:0] pll_freq;
    logic [31:0]        nco_tdata;
    logic               nco_tvalid;
    logic signed [15:0] pll_cos;
    logic signed [15:0] pll_sin;

    sv_nco_cordic #(
        .PHASE_W     (32),
        .USE_LUT_DSP (1'b1)
    ) u_pll_nco (
        .clk           (clk),
        .rst_n         (rst_n),
        .enable        (nco_en),
        .freq_word     (32'd0),
        .phase_offset  (pll_phase),
        .m_axis_tdata  (nco_tdata),
        .m_axis_tvalid (nco_tvalid),
        .m_axis_tready (1'b1)
    );

    assign pll_freq_out = pll_freq;

    // -------------------------------------------------------------------------
    // Helper Functions
    // -------------------------------------------------------------------------
    function automatic logic signed [15:0] sat_q15(input logic signed [39:0] val);
        if (val > 40'sd32767)       return 16'sd32767;
        else if (val < -40'sd32768) return -16'sd32768;
        else                        return val[15:0];
    endfunction

    function automatic logic signed [15:0] q15_abs(input logic signed [15:0] x);
        if (x == -16'sd32768) return 16'sd32767;
        else if (x < 0)       return -x;
        else                  return x;
    endfunction

    function automatic logic [4:0] msb_pos32(input logic [31:0] x);
        logic [4:0] pos;
        pos = 5'd0;
        for (int b = 0; b < 32; b = b + 1) begin
            if (x[b]) pos = 5'(b);
        end
        return pos;
    endfunction

    // -------------------------------------------------------------------------
    // FSM States
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        ST_CLR    = 3'd0,
        ST_IDLE   = 3'd1,
        ST_FFE    = 3'd2,
        ST_FBF    = 3'd3,
        ST_DECIDE = 3'd4,
        ST_UPD_FF = 3'd5,
        ST_UPD_FB = 3'd6,
        ST_OUT    = 3'd7
    } state_t;

    state_t state;

    logic [FF_W-1:0]    ff_idx;
    logic               cur_tlast;
    logic               cur_train_en;
    logic signed [15:0] cur_train_re;
    logic signed [15:0] cur_train_im;

    logic signed [39:0] acc_ff_re, acc_ff_im;
    logic signed [39:0] acc_fb_re, acc_fb_im;
    logic [31:0]        l1_fb_acc;

    logic signed [15:0] z_ff_re, z_ff_im;
    logic signed [15:0] z_out_re, z_out_im;
    logic signed [15:0] d_ref_re, d_ref_im;
    logic signed [15:0] err_re, err_im;
    logic signed [15:0] err_rot_re, err_rot_im;
    logic [4:0]         l1_shift;

    // Combinational FFE tap product: conj(w_ff) * u_ff
    logic signed [31:0] ff_rr, ff_ii, ff_ri, ff_ir;
    logic signed [39:0] ff_re_term, ff_im_term;
    always_comb begin
        ff_rr = w_ff_re[ff_idx] * u_ff_re[ff_idx];
        ff_ii = w_ff_im[ff_idx] * u_ff_im[ff_idx];
        ff_ri = w_ff_re[ff_idx] * u_ff_im[ff_idx];
        ff_ir = w_ff_im[ff_idx] * u_ff_re[ff_idx];
        ff_re_term = 40'(ff_rr) + 40'(ff_ii);
        ff_im_term = 40'(ff_ri) - 40'(ff_ir);
    end

    // Combinational FBF tap product: conj(w_fb[fb_idx]) * d_fb[fb_hist_addr]
    logic signed [31:0] fb_rr, fb_ii, fb_ri, fb_ir;
    logic signed [39:0] fb_re_term, fb_im_term;
    always_comb begin
        fb_rr = w_fb_re[fb_idx] * d_fb_re[fb_hist_addr];
        fb_ii = w_fb_im[fb_idx] * d_fb_im[fb_hist_addr];
        fb_ri = w_fb_re[fb_idx] * d_fb_im[fb_hist_addr];
        fb_ir = w_fb_im[fb_idx] * d_fb_re[fb_hist_addr];
        fb_re_term = 40'(fb_rr) + 40'(fb_ii);
        fb_im_term = 40'(fb_ri) - 40'(fb_ir);
    end

    // Combinational decision & PLL math in ST_DECIDE
    logic signed [39:0] rot_ff_re_w, rot_ff_im_w;
    logic signed [15:0] z_ff_rot_re_w, z_ff_rot_im_w;
    logic signed [15:0] z_fb_re_w, z_fb_im_w;
    logic signed [15:0] z_out_re_w, z_out_im_w;
    logic signed [15:0] d_ref_re_w, d_ref_im_w;
    logic signed [15:0] err_re_w, err_im_w;
    logic signed [39:0] err_rot_re_w, err_rot_im_w;
    logic signed [39:0] ref_plus_fb_re, ref_plus_fb_im;
    logic signed [39:0] ph_err_full;

    always_comb begin
        rot_ff_re_w   = (40'(z_ff_re) * 40'(pll_cos) + 40'(z_ff_im) * 40'(pll_sin) + 40'sd16384) >>> 15;
        rot_ff_im_w   = (40'(z_ff_im) * 40'(pll_cos) - 40'(z_ff_re) * 40'(pll_sin) + 40'sd16384) >>> 15;
        z_ff_rot_re_w = sat_q15(rot_ff_re_w);
        z_ff_rot_im_w = sat_q15(rot_ff_im_w);

        z_fb_re_w     = sat_q15((acc_fb_re + 40'sd4096) >>> 13);
        z_fb_im_w     = sat_q15((acc_fb_im + 40'sd4096) >>> 13);

        z_out_re_w    = sat_q15(40'(z_ff_rot_re_w) - 40'(z_fb_re_w));
        z_out_im_w    = sat_q15(40'(z_ff_rot_im_w) - 40'(z_fb_im_w));

        if (cur_train_en) begin
            d_ref_re_w = cur_train_re;
            d_ref_im_w = cur_train_im;
        end else begin
            d_ref_re_w = (z_out_re_w >= 0) ? QPSK_LVL : -QPSK_LVL;
            d_ref_im_w = (z_out_im_w >= 0) ? QPSK_LVL : -QPSK_LVL;
        end

        err_re_w = sat_q15(40'(d_ref_re_w) - 40'(z_out_re_w));
        err_im_w = sat_q15(40'(d_ref_im_w) - 40'(z_out_im_w));

        err_rot_re_w = (40'(err_re_w) * 40'(pll_cos) - 40'(err_im_w) * 40'(pll_sin) + 40'sd16384) >>> 15;
        err_rot_im_w = (40'(err_re_w) * 40'(pll_sin) + 40'(err_im_w) * 40'(pll_cos) + 40'sd16384) >>> 15;

        ref_plus_fb_re = 40'(d_ref_re_w) + 40'(z_fb_re_w);
        ref_plus_fb_im = 40'(d_ref_im_w) + 40'(z_fb_im_w);
        ph_err_full    = (40'(z_ff_rot_im_w) * ref_plus_fb_re) - (40'(z_ff_rot_re_w) * ref_plus_fb_im);
    end

    // FFE & FBF LMS/IPNLMS tap update combinational terms
    logic signed [39:0] dff_re, dff_im;
    logic signed [39:0] dfb_re, dfb_im;
    logic [16:0]        wfb_abs;
    logic [16:0]        prop_scale;

    always_comb begin
        if (cur_train_en) begin
            dff_re = (40'(u_ff_re[ff_idx]) * 40'(err_rot_re) + 40'(u_ff_im[ff_idx]) * 40'(err_rot_im)) >>> 21;
            dff_im = (40'(u_ff_im[ff_idx]) * 40'(err_rot_re) - 40'(u_ff_re[ff_idx]) * 40'(err_rot_im)) >>> 21;
        end else begin
            dff_re = (40'(u_ff_re[ff_idx]) * 40'(err_rot_re) + 40'(u_ff_im[ff_idx]) * 40'(err_rot_im)) >>> 23;
            dff_im = (40'(u_ff_im[ff_idx]) * 40'(err_rot_re) - 40'(u_ff_re[ff_idx]) * 40'(err_rot_im)) >>> 23;
        end

        wfb_abs = 17'(q15_abs(w_fb_re[fb_idx])) + 17'(q15_abs(w_fb_im[fb_idx]));
        prop_scale = 17'd4 + ((wfb_abs << 3) >> (l1_shift > 5'd4 ? l1_shift : 5'd4));
        if (prop_scale > 17'd12) prop_scale = 17'd12;

        if (cur_train_en) begin
            dfb_re = ((40'(d_fb_re[fb_hist_addr]) * 40'(err_re) + 40'(d_fb_im[fb_hist_addr]) * 40'(err_im)) * 40'(signed'({1'b0, prop_scale}))) >>> 24;
            dfb_im = ((40'(d_fb_im[fb_hist_addr]) * 40'(err_re) - 40'(d_fb_re[fb_hist_addr]) * 40'(err_im)) * 40'(signed'({1'b0, prop_scale}))) >>> 24;
        end else begin
            dfb_re = ((40'(d_fb_re[fb_hist_addr]) * 40'(err_re) + 40'(d_fb_im[fb_hist_addr]) * 40'(err_im)) * 40'(signed'({1'b0, prop_scale}))) >>> 25;
            dfb_im = ((40'(d_fb_im[fb_hist_addr]) * 40'(err_re) - 40'(d_fb_re[fb_hist_addr]) * 40'(err_im)) * 40'(signed'({1'b0, prop_scale}))) >>> 25;
        end
    end

    assign s_axis_tready = (state == ST_IDLE);

    integer i;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state         <= ST_CLR;
            ff_idx        <= '0;
            fb_idx        <= '0;
            fb_wr_ptr     <= '0;
            cur_tlast     <= 1'b0;
            cur_train_en  <= 1'b0;
            cur_train_re  <= '0;
            cur_train_im  <= '0;
            acc_ff_re     <= '0;
            acc_ff_im     <= '0;
            acc_fb_re     <= '0;
            acc_fb_im     <= '0;
            l1_fb_acc     <= '0;
            z_ff_re       <= '0;
            z_ff_im       <= '0;
            z_out_re      <= '0;
            z_out_im      <= '0;
            d_ref_re      <= '0;
            d_ref_im      <= '0;
            err_re        <= '0;
            err_im        <= '0;
            err_rot_re    <= '0;
            err_rot_im    <= '0;
            l1_shift      <= 5'd10;
            pll_phase     <= 32'd0;
            pll_freq      <= 32'sd0;
            pll_cos       <= 16'sd32760;
            pll_sin       <= 16'sd0;
            nco_en        <= 1'b0;
            m_axis_tdata  <= 32'd0;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;
            err_sq_out    <= 32'd0;

            for (i = 0; i < N_FF; i = i + 1) begin
                u_ff_re[i] <= 16'sd0;
                u_ff_im[i] <= 16'sd0;
                w_ff_re[i] <= (i == CURSOR) ? 16'sd8192 : 16'sd0;
                w_ff_im[i] <= 16'sd0;
            end
        end else begin
            nco_en <= 1'b0;
            if (nco_tvalid) begin
                pll_cos <= signed'(nco_tdata[15:0]);
                pll_sin <= signed'(nco_tdata[31:16]);
            end

            if (weights_clear) begin
                state     <= ST_CLR;
                fb_idx    <= '0;
                fb_wr_ptr <= '0;
                pll_phase <= 32'd0;
                pll_freq  <= 32'sd0;
                pll_cos   <= 16'sd32760;
                pll_sin   <= 16'sd0;
                for (i = 0; i < N_FF; i = i + 1) begin
                    u_ff_re[i] <= 16'sd0;
                    u_ff_im[i] <= 16'sd0;
                    w_ff_re[i] <= (i == CURSOR) ? 16'sd8192 : 16'sd0;
                    w_ff_im[i] <= 16'sd0;
                end
            end else begin
                case (state)
                    ST_CLR: begin
                        d_fb_re[fb_idx] <= 16'sd0;
                        d_fb_im[fb_idx] <= 16'sd0;
                        w_fb_re[fb_idx] <= 16'sd0;
                        w_fb_im[fb_idx] <= 16'sd0;
                        if (fb_idx == FB_W'(N_FB - 1)) begin
                            fb_idx <= '0;
                            state  <= ST_IDLE;
                        end else begin
                            fb_idx <= fb_idx + FB_W'(1);
                        end
                    end

                    ST_IDLE: begin
                        m_axis_tvalid <= 1'b0;
                        if (s_axis_tvalid) begin
                            cur_tlast    <= s_axis_tlast;
                            cur_train_en <= train_en;
                            cur_train_re <= signed'(s_train_tdata[15:0]);
                            cur_train_im <= signed'(s_train_tdata[31:16]);

                            if (!dfe_enable) begin
                                m_axis_tdata  <= s_axis_tdata;
                                m_axis_tlast  <= s_axis_tlast;
                                m_axis_tvalid <= 1'b1;
                                state         <= ST_OUT;
                            end else begin
                                for (i = N_FF - 1; i > 0; i = i - 1) begin
                                    u_ff_re[i] <= u_ff_re[i-1];
                                    u_ff_im[i] <= u_ff_im[i-1];
                                end
                                u_ff_re[0] <= signed'(s_axis_tdata[15:0]);
                                u_ff_im[0] <= signed'(s_axis_tdata[31:16]);

                                acc_ff_re <= '0;
                                acc_ff_im <= '0;
                                acc_fb_re <= '0;
                                acc_fb_im <= '0;
                                l1_fb_acc <= 32'd0;
                                ff_idx    <= '0;
                                fb_idx    <= '0;
                                nco_en    <= 1'b1;
                                state     <= ST_FFE;
                            end
                        end
                    end

                    ST_FFE: begin
                        acc_ff_re <= acc_ff_re + ff_re_term;
                        acc_ff_im <= acc_ff_im + ff_im_term;
                        if (ff_idx == FF_W'(N_FF - 1)) begin
                            z_ff_re <= sat_q15((acc_ff_re + ff_re_term + 40'sd4096) >>> 13);
                            z_ff_im <= sat_q15((acc_ff_im + ff_im_term + 40'sd4096) >>> 13);
                            state   <= ST_FBF;
                        end else begin
                            ff_idx <= ff_idx + FF_W'(1);
                        end
                    end

                    ST_FBF: begin
                        acc_fb_re <= acc_fb_re + fb_re_term;
                        acc_fb_im <= acc_fb_im + fb_im_term;
                        l1_fb_acc <= l1_fb_acc + {16'd0, q15_abs(w_fb_re[fb_idx])} + {16'd0, q15_abs(w_fb_im[fb_idx])};
                        if (fb_idx == FB_W'(N_FB - 1)) begin
                            state <= ST_DECIDE;
                        end else begin
                            fb_idx <= fb_idx + FB_W'(1);
                        end
                    end

                    ST_DECIDE: begin
                        z_out_re   <= z_out_re_w;
                        z_out_im   <= z_out_im_w;
                        d_ref_re   <= d_ref_re_w;
                        d_ref_im   <= d_ref_im_w;
                        err_re     <= err_re_w;
                        err_im     <= err_im_w;
                        err_rot_re <= sat_q15(err_rot_re_w);
                        err_rot_im <= sat_q15(err_rot_im_w);
                        err_sq_out <= 32'(40'(err_re_w) * 40'(err_re_w) + 40'(err_im_w) * 40'(err_im_w));
                        l1_shift   <= msb_pos32(l1_fb_acc | 32'd256);

                        if (cur_train_en) begin
                            pll_freq  <= pll_freq  + 32'(ph_err_full >>> 11);
                            pll_phase <= pll_phase + 32'(ph_err_full >>> 5) + 32'(pll_freq);
                        end else begin
                            pll_freq  <= pll_freq  + 32'(ph_err_full >>> 13);
                            pll_phase <= pll_phase + 32'(ph_err_full >>> 6) + 32'(pll_freq);
                        end

                        ff_idx <= '0;
                        state  <= ST_UPD_FF;
                    end

                    ST_UPD_FF: begin
                        w_ff_re[ff_idx] <= sat_q15(40'(w_ff_re[ff_idx]) + dff_re);
                        w_ff_im[ff_idx] <= sat_q15(40'(w_ff_im[ff_idx]) + dff_im);
                        if (ff_idx == FF_W'(N_FF - 1)) begin
                            fb_idx <= '0;
                            state  <= ST_UPD_FB;
                        end else begin
                            ff_idx <= ff_idx + FF_W'(1);
                        end
                    end

                    ST_UPD_FB: begin
                        w_fb_re[fb_idx] <= sat_q15(40'(w_fb_re[fb_idx]) - dfb_re);
                        w_fb_im[fb_idx] <= sat_q15(40'(w_fb_im[fb_idx]) - dfb_im);
                        if (fb_idx == FB_W'(N_FB - 1)) begin
                            d_fb_re[fb_wr_ptr] <= d_ref_re;
                            d_fb_im[fb_wr_ptr] <= d_ref_im;
                            fb_wr_ptr          <= fb_wr_ptr + FB_W'(1);

                            m_axis_tdata  <= {z_out_im, z_out_re};
                            m_axis_tlast  <= cur_tlast;
                            m_axis_tvalid <= 1'b1;
                            state         <= ST_OUT;
                        end else begin
                            fb_idx <= fb_idx + FB_W'(1);
                        end
                    end

                    ST_OUT: begin
                        if (m_axis_tready) begin
                            m_axis_tvalid <= 1'b0;
                            state         <= ST_IDLE;
                        end
                    end

                    default: begin
                        state <= ST_IDLE;
                    end
                endcase
            end
        end
    end

endmodule
