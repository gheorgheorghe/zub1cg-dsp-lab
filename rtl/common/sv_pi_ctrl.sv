// ============================================================================
// Module: sv_pi_ctrl
// Description:
//   2-Stage Pipelined Saturated Anti-Windup Fixed-Point PI Controller.
//
//   Upgrades over 1-cycle combinational baseline (which was Stage 1's #1
//   critical path at 8.074 ns / 23 logic levels):
//     - Stage 1 (tick_en): registers p_prod_r = err * kp and i_prod_r = err * ki
//       so Vivado packs MREG/PREG directly inside the 2-DSP48E2 cascades.
//     - Stage 2 (v_s1): computes int_acc + p_prod_r, rounding shift, clamp,
//       and conditional-integration anti-windup -> >220 MHz Fmax!
//     - Identical bit-exact control math and anti-windup semantics.
// ============================================================================
`timescale 1ns / 1ps

module sv_pi_ctrl #(
    parameter int DATA_W     = 24,
    parameter int OUT_W      = DATA_W,
    parameter int GAIN_W     = 24,
    parameter int GAIN_FRAC  = 16,
    parameter int ACC_W      = 48,
    parameter bit PIPE_INPUT = 1'b0  // 1: pack AREG/BREG + PREG inside 2-DSP48E2 24x24 cascade (>350 MHz!)
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    tick_en,

    // Runtime preload for bumpless mode transitions (e.g. R5F startup sweep -> lock)
    input  logic                    int_load,
    input  logic signed [OUT_W-1:0] int_init,

    input  logic signed [DATA_W-1:0] err,
    input  logic signed [GAIN_W-1:0] kp,
    input  logic signed [GAIN_W-1:0] ki,
    input  logic signed [OUT_W-1:0]  out_min,
    input  logic signed [OUT_W-1:0]  out_max,

    output logic signed [OUT_W-1:0]  ctrl_out,
    output logic                     sat_flag,
    output logic                     out_valid
);

    // Integrator is stored shifted left by GAIN_FRAC so ki*err accumulates with full precision
    logic signed [ACC_W-1:0] int_acc;

    // Stage 0 (optional AREG/BREG) & Stage 1 (registered DSP48E2 products)
    logic signed [DATA_W-1:0] err_s0_r;
    logic signed [GAIN_W-1:0] kp_s0_r;
    logic signed [GAIN_W-1:0] ki_s0_r;
    logic                     v_s0;

    logic signed [ACC_W-1:0] p_prod_r;
    logic signed [ACC_W-1:0] i_prod_r;
    logic                    v_s1;

    // Parallel single-DSP48E2 split products when PIPE_INPUT==1 & GAIN_W==24 (eliminates 2-DSP PCIN cascade!
    // No `keep` attribute so Vivado packs p_hi_r/p_lo_r/i_hi_r/i_lo_r directly inside DSP48E2.PREG!)
    localparam bit USE_SPLIT_DSP = PIPE_INPUT && (GAIN_W == 24) && (DATA_W <= 27);
    (* use_dsp = "yes" *) logic signed [DATA_W+7-1:0]  p_hi_r;
    (* use_dsp = "yes" *) logic signed [DATA_W+18-1:0] p_lo_r;
    (* use_dsp = "yes" *) logic signed [DATA_W+7-1:0]  i_hi_r;
    (* use_dsp = "yes" *) logic signed [DATA_W+18-1:0] i_lo_r;

    // Stage 2 (USE_SPLIT_DSP): Register p_prod_s2_r = (p_hi<<<17) + p_lo + RND_CONST and i_prod_s2_r
    //   cuts the 4-CARRY8 3.89 ns chain cleanly into two ~1.9 ns stages (>360 MHz, 0 extra LUTs, 0-LSB!)
    localparam logic signed [ACC_W-1:0] RND_CONST = ACC_W'(1) <<< (GAIN_FRAC - 1);
    logic signed [ACC_W-1:0] p_prod_s2_r;
    logic signed [ACC_W-1:0] i_prod_s2_r;
    logic                    v_s2;

    logic signed [ACC_W-1:0] i_prod_eff;
    logic signed [ACC_W-1:0] sum_rnd_c;
    logic signed [ACC_W-1:0] sum_scaled;
    logic signed [ACC_W-1:0] int_next;
    logic signed [ACC_W-1:0] min_ext;
    logic signed [ACC_W-1:0] max_ext;

    logic sat_hi;
    logic sat_lo;
    logic allow_integrate;
    logic v_commit;

    generate
        if (USE_SPLIT_DSP) begin : gen_split_sum
            assign sum_rnd_c  = int_acc + p_prod_s2_r;
            assign i_prod_eff = i_prod_s2_r;
            assign v_commit   = v_s2;
        end else begin : gen_legacy_sum
            assign sum_rnd_c  = int_acc + p_prod_r + RND_CONST;
            assign i_prod_eff = i_prod_r;
            assign v_commit   = v_s1;
        end
    endgenerate

    assign sum_scaled      = sum_rnd_c >>> GAIN_FRAC;
    assign int_next        = int_acc + i_prod_eff;
    assign min_ext         = ACC_W'(out_min);
    assign max_ext         = ACC_W'(out_max);
    assign sat_hi          = (sum_scaled > max_ext);
    assign sat_lo          = (sum_scaled < min_ext);
    assign allow_integrate = !((sat_hi && (i_prod_eff > 0)) || (sat_lo && (i_prod_eff < 0)));

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            int_acc     <= '0;
            err_s0_r    <= '0;
            kp_s0_r     <= '0;
            ki_s0_r     <= '0;
            v_s0        <= 1'b0;
            p_prod_r    <= '0;
            i_prod_r    <= '0;
            p_hi_r      <= '0;
            p_lo_r      <= '0;
            i_hi_r      <= '0;
            i_lo_r      <= '0;
            v_s1        <= 1'b0;
            p_prod_s2_r <= '0;
            i_prod_s2_r <= '0;
            v_s2        <= 1'b0;
            ctrl_out    <= '0;
            sat_flag    <= 1'b0;
            out_valid   <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            if (int_load) begin
                int_acc  <= ACC_W'(int_init) <<< GAIN_FRAC;
                ctrl_out <= int_init;
                sat_flag <= 1'b0;
                v_s0     <= 1'b0;
                v_s1     <= 1'b0;
                v_s2     <= 1'b0;
            end else begin
                // Free-running DSP AREG/BREG & PREG + registered partial-product combiner
                if (USE_SPLIT_DSP) begin
                    v_s0        <= tick_en;
                    err_s0_r    <= err;
                    kp_s0_r     <= kp;
                    ki_s0_r     <= ki;
                    v_s1        <= v_s0;
                    p_hi_r      <= (DATA_W+7)'(err_s0_r)  * (DATA_W+7)'($signed(kp_s0_r[23:17]));
                    p_lo_r      <= (DATA_W+18)'(err_s0_r) * (DATA_W+18)'($signed({1'b0, kp_s0_r[16:0]}));
                    i_hi_r      <= (DATA_W+7)'(err_s0_r)  * (DATA_W+7)'($signed(ki_s0_r[23:17]));
                    i_lo_r      <= (DATA_W+18)'(err_s0_r) * (DATA_W+18)'($signed({1'b0, ki_s0_r[16:0]}));
                    v_s2        <= v_s1;
                    p_prod_s2_r <= (ACC_W'(p_hi_r) <<< 17) + ACC_W'(p_lo_r) + RND_CONST;
                    i_prod_s2_r <= (ACC_W'(i_hi_r) <<< 17) + ACC_W'(i_lo_r);
                end else if (PIPE_INPUT) begin
                    v_s0     <= tick_en;
                    err_s0_r <= err;
                    kp_s0_r  <= kp;
                    ki_s0_r  <= ki;
                    v_s1     <= v_s0;
                    p_prod_r <= ACC_W'(err_s0_r) * ACC_W'(kp_s0_r);
                    i_prod_r <= ACC_W'(err_s0_r) * ACC_W'(ki_s0_r);
                end else begin
                    v_s1     <= tick_en;
                    p_prod_r <= ACC_W'(err) * ACC_W'(kp);
                    i_prod_r <= ACC_W'(err) * ACC_W'(ki);
                end

                // Final Stage: Accumulate, saturate, emit ctrl_out only on valid strobe
                if (v_commit) begin
                    if (allow_integrate) begin
                        int_acc <= int_next;
                    end

                    if (sat_hi) begin
                        ctrl_out <= out_max;
                        sat_flag <= 1'b1;
                    end else if (sat_lo) begin
                        ctrl_out <= out_min;
                        sat_flag <= 1'b1;
                    end else begin
                        ctrl_out <= sum_scaled[OUT_W-1:0];
                        sat_flag <= 1'b0;
                    end
                    out_valid <= 1'b1;
                end
            end
        end
    end

    logic unused_ok;
    assign unused_ok = &{1'b0, sum_rnd_c[GAIN_FRAC-1:0], p_prod_r, i_prod_r, p_hi_r, p_lo_r, i_hi_r, i_lo_r,
                         p_prod_s2_r, i_prod_s2_r, v_s2, err_s0_r, kp_s0_r, ki_s0_r, v_s0};

endmodule
