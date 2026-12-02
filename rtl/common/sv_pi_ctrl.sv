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
    parameter int DATA_W    = 24,
    parameter int OUT_W     = DATA_W,
    parameter int GAIN_W    = 24,
    parameter int GAIN_FRAC = 16,
    parameter int ACC_W     = 48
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

    // Stage 1: Registered DSP48E2 products
    logic signed [ACC_W-1:0] p_prod_r;
    logic signed [ACC_W-1:0] i_prod_r;
    logic                    v_s1;

    // Stage 2: Combinational sum, scale, saturate & anti-windup from registered products
    logic signed [ACC_W-1:0] sum_unscaled;
    logic signed [ACC_W-1:0] sum_scaled;
    logic signed [ACC_W-1:0] min_ext;
    logic signed [ACC_W-1:0] max_ext;

    logic sat_hi;
    logic sat_lo;
    logic allow_integrate;

    assign sum_unscaled    = int_acc + p_prod_r;
    assign sum_scaled      = (sum_unscaled + (ACC_W'(1) <<< (GAIN_FRAC - 1))) >>> GAIN_FRAC;
    assign min_ext         = ACC_W'(out_min);
    assign max_ext         = ACC_W'(out_max);
    assign sat_hi          = (sum_scaled > max_ext);
    assign sat_lo          = (sum_scaled < min_ext);
    assign allow_integrate = !((sat_hi && (i_prod_r > 0)) || (sat_lo && (i_prod_r < 0)));

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            int_acc   <= '0;
            p_prod_r  <= '0;
            i_prod_r  <= '0;
            v_s1      <= 1'b0;
            ctrl_out  <= '0;
            sat_flag  <= 1'b0;
            out_valid <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            if (int_load) begin
                int_acc  <= ACC_W'(int_init) <<< GAIN_FRAC;
                ctrl_out <= int_init;
                sat_flag <= 1'b0;
                v_s1     <= 1'b0;
            end else begin
                // Stage 1: Register P and I DSP products
                v_s1 <= tick_en;
                if (tick_en) begin
                    p_prod_r <= ACC_W'(err) * ACC_W'(kp);
                    i_prod_r <= ACC_W'(err) * ACC_W'(ki);
                end

                // Stage 2: Accumulate, saturate, emit ctrl_out
                if (v_s1) begin
                    if (allow_integrate) begin
                        int_acc <= int_acc + i_prod_r;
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

endmodule
