// ============================================================================
// Module: sv_lockin
// Description:
//   3-stage cascaded I/Q lock-in demodulator (zero-DSP shift-based LPF,
//   2 DSP48E2 multipliers for I/Q mixing, registered rounded output stage
//   for 200+ MHz timing closure into downstream PI controllers).
//
//   Convention matching model/mems_gyro_model.py:
//     out_i = LPF_3[ 2 * sig_in * sin_in ]   (Drive: DX amplitude | Sense: SX rate)
//     out_q = LPF_3[ 2 * sig_in * cos_in ]   (Drive: DY phase err | Sense: SY quad)
//
//   Fixed-point scaling:
//     sig_in : signed 16-bit Q2.14 (1.0 = 16384) or 24-bit Q2.22
//     sin_in, cos_in : signed 16-bit Q1.15 from sv_nco_cordic (1.0 = 32760)
//     3-stage 1-pole IIR: y[n+1] = y[n] + ((x[n] - y[n]) >>> lpf_shift)
//     out_i, out_q : registered signed 24-bit Q2.22 (1.0 = 4,194,304)
// ============================================================================
`timescale 1ns / 1ps

module sv_lockin #(
    parameter int IN_W     = 16,
    parameter int OUT_W    = 24,
    parameter bit SPLIT_S1 = 1'b0  // 1: advance S2/S3 on tick_en and defer AREG-pipelined S1 mix to sample_s1_en (II=14 0-LSB!)
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    tick_en,
    input  logic                    sample_s1_en,

    input  logic [3:0]              lpf_shift, // 1..12 (fc ~ fs / (2*pi*2^lpf_shift))
    input  logic signed [IN_W-1:0]  sig_in,    // Q2.(IN_W-2) pickoff (16b Q2.14 or 24b Q2.22)
    input  logic signed [15:0]      cos_in,    // Q1.15 NCO cos
    input  logic signed [15:0]      sin_in,    // Q1.15 NCO sin

    output logic signed [OUT_W-1:0] out_i,     // Q2.22: LPF(2 * sig * sin)
    output logic signed [OUT_W-1:0] out_q,     // Q2.22: LPF(2 * sig * cos)
    output logic                    out_valid
);

    // Stage 0: Registered I/Q mixing (maps cleanly to 2 DSP48E2 slices: up to 24x16)
    localparam int MIX_W     = IN_W + 16;
    localparam int LPF_W     = 44;
    localparam int MIX_SHIFT = 38 - (IN_W + 13) + 1; // 10 for IN_W=16, 2 for IN_W=24 (includes 2x lock-in factor)
    localparam int OUT_SHIFT = 38 - 22;              // 16: Q6.38 -> Q2.22

    logic signed [IN_W-1:0]  sig_s1_r;
    logic signed [15:0]      cos_s1_r;
    logic signed [15:0]      sin_s1_r;
    logic                    s1_a_valid;

    logic signed [MIX_W-1:0] mix_i_reg;
    logic signed [MIX_W-1:0] mix_q_reg;
    logic                    mix_valid;
    logic                    lpf_valid;

    logic signed [LPF_W-1:0] i_s1, i_s2, i_s3;
    logic signed [LPF_W-1:0] q_s1, q_s2, q_s3;

    logic signed [LPF_W-1:0] mix_i_q38;
    logic signed [LPF_W-1:0] mix_q_q38;

    assign mix_i_q38 = LPF_W'(mix_i_reg) <<< MIX_SHIFT;
    assign mix_q_q38 = LPF_W'(mix_q_reg) <<< MIX_SHIFT;

    // Round Q6.38 -> Q2.22 (24-bit signed) and register to isolate downstream PI DSPs
    logic signed [LPF_W-1:0] i_rnd;
    logic signed [LPF_W-1:0] q_rnd;
    assign i_rnd = i_s3 + (LPF_W'(1) <<< (OUT_SHIFT - 1));
    assign q_rnd = q_s3 + (LPF_W'(1) <<< (OUT_SHIFT - 1));

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sig_s1_r   <= '0;
            cos_s1_r   <= '0;
            sin_s1_r   <= '0;
            s1_a_valid <= 1'b0;
            mix_i_reg  <= '0;
            mix_q_reg  <= '0;
            mix_valid  <= 1'b0;
            lpf_valid  <= 1'b0;
            i_s1       <= '0;
            i_s2       <= '0;
            i_s3       <= '0;
            q_s1       <= '0;
            q_s2       <= '0;
            q_s3       <= '0;
            out_i      <= '0;
            out_q      <= '0;
            out_valid  <= 1'b0;
        end else if (!SPLIT_S1) begin
            // Legacy 3-cycle sequential mode (default for standalone sv_lockin testbenches)
            mix_valid <= tick_en;
            if (tick_en) begin
                mix_i_reg <= MIX_W'(sig_in) * MIX_W'(sin_in);
                mix_q_reg <= MIX_W'(sig_in) * MIX_W'(cos_in);
            end

            lpf_valid <= mix_valid;
            if (mix_valid) begin
                i_s1 <= i_s1 + ((mix_i_q38 - i_s1) >>> lpf_shift);
                i_s2 <= i_s2 + ((i_s1      - i_s2) >>> lpf_shift);
                i_s3 <= i_s3 + ((i_s2      - i_s3) >>> lpf_shift);

                q_s1 <= q_s1 + ((mix_q_q38 - q_s1) >>> lpf_shift);
                q_s2 <= q_s2 + ((q_s1      - q_s2) >>> lpf_shift);
                q_s3 <= q_s3 + ((q_s2      - q_s3) >>> lpf_shift);
            end

            out_valid <= lpf_valid;
            if (lpf_valid) begin
                out_i <= i_rnd[OUT_SHIFT +: OUT_W];
                out_q <= q_rnd[OUT_SHIFT +: OUT_W];
            end
        end else begin
            // Tier 3 0-LSB Split-IIR Mode (enables full Ctrl || Plant overlap down to II=14 @ 280+ MHz!):
            //   - S2 & S3 depend only on previous-tick (S1, S2, S3), advancing immediately on tick_en (2-cyc out_valid!)
            //   - S1 samples current-tick pickoff on sample_s1_en with full DSP AREG/BREG + MREG pipelining (>380 MHz!)
            lpf_valid <= tick_en;
            if (tick_en) begin
                i_s2 <= i_s2 + ((i_s1 - i_s2) >>> lpf_shift);
                i_s3 <= i_s3 + ((i_s2 - i_s3) >>> lpf_shift);
                q_s2 <= q_s2 + ((q_s1 - q_s2) >>> lpf_shift);
                q_s3 <= q_s3 + ((q_s2 - q_s3) >>> lpf_shift);
            end

            out_valid <= lpf_valid;
            if (lpf_valid) begin
                out_i <= i_rnd[OUT_SHIFT +: OUT_W];
                out_q <= q_rnd[OUT_SHIFT +: OUT_W];
            end

            s1_a_valid <= sample_s1_en;
            if (sample_s1_en) begin
                sig_s1_r <= sig_in;
                cos_s1_r <= cos_in;
                sin_s1_r <= sin_in;
            end

            mix_valid <= s1_a_valid;
            if (s1_a_valid) begin
                mix_i_reg <= MIX_W'(sig_s1_r) * MIX_W'(sin_s1_r);
                mix_q_reg <= MIX_W'(sig_s1_r) * MIX_W'(cos_s1_r);
            end

            if (mix_valid) begin
                i_s1 <= i_s1 + ((mix_i_q38 - i_s1) >>> lpf_shift);
                q_s1 <= q_s1 + ((mix_q_q38 - q_s1) >>> lpf_shift);
            end
        end
    end

    logic unused_ok;
    assign unused_ok = &{1'b0, i_rnd[LPF_W-1:OUT_SHIFT+OUT_W], i_rnd[OUT_SHIFT-1:0],
                         q_rnd[LPF_W-1:OUT_SHIFT+OUT_W], q_rnd[OUT_SHIFT-1:0]};

endmodule
