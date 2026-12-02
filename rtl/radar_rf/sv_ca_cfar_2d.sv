// ============================================================================
// Module: sv_ca_cfar_2d
// Description:
//   Parameterized streaming 2D Cell-Averaging CFAR (CA-CFAR) detector with
//   optional 3x3 Non-Maximum Suppression (NMS) local-maximum peak clustering,
//   operating on a column-major N_RANGE x M_PULSES RDM power surface (I^2+Q^2).
//
//   - Circular wrap on the Doppler axis (mod M_PULSES, matching Pulse-Doppler
//     velocity folding); range edge cells within H_R = G_R + T_R of boundaries
//     are masked (matching real radar blind-zone / edge masking).
//   - True streaming line-buffer architecture: stores only (2*H_R + 1) range
//     columns (9 x M_PULSES x 32b = 9 Kb @ M=32, 72 Kb @ M=256) rather than
//     the full RDM, using separable horizontal + sliding vertical box sums.
//   - Exact division-free fixed-point threshold comparison:
//       (CUT * N_REF) << 8 > sum_train * alpha_q8
//     where alpha_q8 is unsigned Q8.8 (e.g. alpha=12.0 -> 16'd3072).
//   - Outputs (det_valid, det_range_bin, det_doppler_bin, det_cut_power,
//     det_noise_est) ready to stream directly into the ZU1CG INT8 neural tracker.
// ============================================================================
`timescale 1ns / 1ps

module sv_ca_cfar_2d #(
    parameter int N_RANGE  = 64,
    parameter int M_PULSES = 32,
    parameter int G_R      = 1,
    parameter int G_D      = 1,
    parameter int T_R      = 3,
    parameter int T_D      = 2,
    parameter int POW_W    = 32
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Configuration
    input  logic [15:0]                 alpha_q8,       // Unsigned Q8.8 CFAR multiplier
    input  logic                        nms_en,         // 1 = 3x3 local maximum peak filter

    // Streaming column-major RDM power input: (range r, doppler d = 0..M_PULSES-1)
    input  logic                        in_valid,
    output logic                        in_ready,
    input  logic [$clog2(N_RANGE)-1:0]  in_range_idx,
    input  logic [$clog2(M_PULSES)-1:0] in_doppler_idx,
    input  logic [POW_W-1:0]            in_power,

    // Streaming detection outputs
    output logic                        det_valid,
    output logic [$clog2(N_RANGE)-1:0]  det_range_bin,
    output logic [$clog2(M_PULSES)-1:0] det_doppler_bin,
    output logic [POW_W-1:0]            det_cut_power,
    output logic [POW_W-1:0]            det_noise_est,

    output logic                        frame_done,
    output logic                        busy
);

    localparam int R_W           = $clog2(N_RANGE);
    localparam int D_W           = $clog2(M_PULSES);
    localparam int H_R           = G_R + T_R;
    localparam int H_D           = G_D + T_D;
    localparam int WIN_R         = 2 * H_R + 1;
    localparam int WIN_D         = 2 * H_D + 1;
    localparam int GRD_R_W       = 2 * G_R + 1;
    localparam int GRD_D_W       = 2 * G_D + 1;
    localparam int N_REF         = (WIN_R * WIN_D) - (GRD_R_W * GRD_D_W);
    localparam int SLOT_W        = $clog2(WIN_R);
    localparam int PRIME_W       = $clog2(WIN_D + 1);
    localparam int ROW_SUM_W     = POW_W + $clog2(WIN_R + 1);
    localparam int ACC_W         = POW_W + $clog2((WIN_D + 1) * WIN_R) + 1;
    localparam int CMP_W         = ACC_W + 16;
    localparam int INV_N_REF_Q16 = (65536 + (N_REF / 2)) / N_REF;

    // Circular column buffer: WIN_R banks x M_PULSES depth
    logic [POW_W-1:0]     col_buf   [0:WIN_R-1][0:M_PULSES-1];
    logic [ROW_SUM_W-1:0] row_outer [0:M_PULSES-1];
    logic [ROW_SUM_W-1:0] row_guard [0:M_PULSES-1];

    // Helper: wrap slot index modulo WIN_R
    function automatic logic [SLOT_W-1:0] wrap_slot(input int idx);
        int m;
        m = idx % WIN_R;
        if (m < 0) m = m + WIN_R;
        return SLOT_W'(m);
    endfunction

    typedef enum logic [1:0] {
        ST_INGEST  = 2'd0,
        ST_ROW_SUM = 2'd1,
        ST_PRIME   = 2'd2,
        ST_EVAL    = 2'd3
    } state_t;

    state_t               state;
    logic [SLOT_W-1:0]    wr_slot;
    logic [R_W-1:0]       cur_col_r;
    logic [R_W-1:0]       cut_r;
    logic [SLOT_W-1:0]    center_slot;
    logic [SLOT_W-1:0]    left_slot;
    logic [SLOT_W-1:0]    right_slot;
    logic [D_W-1:0]       scan_d;
    logic [PRIME_W-1:0]   prime_k;
    logic [ACC_W-1:0]     outer_acc;
    logic [ACC_W-1:0]     guard_acc;

    // Combinational horizontal sums across WIN_R columns at row scan_d
    logic [ROW_SUM_W-1:0] row_outer_comb;
    logic [ROW_SUM_W-1:0] row_guard_comb;

    always_comb begin
        row_outer_comb = '0;
        row_guard_comb = '0;
        for (int s = 0; s < WIN_R; s++) begin
            row_outer_comb = row_outer_comb + {{(ROW_SUM_W - POW_W){1'b0}}, col_buf[s][scan_d]};
        end
        for (int dr = -G_R; dr <= G_R; dr++) begin
            logic [SLOT_W-1:0] gs;
            gs = wrap_slot(int'(center_slot) + dr);
            row_guard_comb = row_guard_comb + {{(ROW_SUM_W - POW_W){1'b0}}, col_buf[gs][scan_d]};
        end
    end

    // Combinational CFAR threshold & 3x3 NMS evaluation for (cut_r, scan_d)
    logic [ACC_W-1:0]     sum_train_comb;
    logic [POW_W-1:0]     cut_pow_comb;
    logic [CMP_W-1:0]     lhs_comb;
    logic [CMP_W-1:0]     rhs_comb;
    logic [ACC_W+16-1:0]  noise_prod_comb;
    logic [POW_W-1:0]     noise_est_comb;
    logic                 cfar_hit_comb;
    logic                 is_local_max_comb;
    logic [D_W-1:0]       d_prev, d_next;
    logic [D_W-1:0]       d_prime_idx;
    logic [D_W-1:0]       d_out_sub, d_out_add, d_grd_sub, d_grd_add;

    always_comb begin
        sum_train_comb  = outer_acc - guard_acc;
        cut_pow_comb    = col_buf[center_slot][scan_d];

        // Exact division-free threshold: (CUT * N_REF) << 8 > sum_train * alpha_q8
        lhs_comb        = (CMP_W'(cut_pow_comb) * CMP_W'(N_REF)) << 8;
        rhs_comb        = CMP_W'(sum_train_comb) * CMP_W'(alpha_q8);
        cfar_hit_comb   = (lhs_comb > rhs_comb);

        // Fixed-point reciprocal estimate of mean training noise power
        noise_prod_comb = ({{16{1'b0}}, sum_train_comb} * (ACC_W+16)'(INV_N_REF_Q16)) + (ACC_W+16)'(32768);
        noise_est_comb  = noise_prod_comb[16 +: POW_W];

        // Circular Doppler neighbor indices (power-of-2 wrap)
        d_prev          = scan_d - D_W'(1);
        d_next          = scan_d + D_W'(1);
        d_prime_idx     = D_W'(int'(prime_k) - H_D);
        d_out_sub       = scan_d - D_W'(H_D);
        d_out_add       = scan_d + D_W'(H_D + 1);
        d_grd_sub       = scan_d - D_W'(G_D);
        d_grd_add       = scan_d + D_W'(G_D + 1);

        // 3x3 local maximum with deterministic lexicographic tie-breaking
        is_local_max_comb =
            (cut_pow_comb >  col_buf[left_slot][d_prev])   &&
            (cut_pow_comb >  col_buf[left_slot][scan_d])   &&
            (cut_pow_comb >  col_buf[left_slot][d_next])   &&
            (cut_pow_comb >  col_buf[center_slot][d_prev]) &&
            (cut_pow_comb >= col_buf[center_slot][d_next]) &&
            (cut_pow_comb >= col_buf[right_slot][d_prev])  &&
            (cut_pow_comb >= col_buf[right_slot][scan_d])  &&
            (cut_pow_comb >= col_buf[right_slot][d_next]);
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state           <= ST_INGEST;
            wr_slot         <= '0;
            cur_col_r       <= '0;
            cut_r           <= '0;
            center_slot     <= '0;
            left_slot       <= '0;
            right_slot      <= '0;
            scan_d          <= '0;
            prime_k         <= '0;
            outer_acc       <= '0;
            guard_acc       <= '0;
            det_valid       <= 1'b0;
            det_range_bin   <= '0;
            det_doppler_bin <= '0;
            det_cut_power   <= '0;
            det_noise_est   <= '0;
            frame_done      <= 1'b0;
        end else begin
            det_valid  <= 1'b0;
            frame_done <= 1'b0;

            unique case (state)
                ST_INGEST: begin
                    if (in_valid) begin
                        col_buf[wr_slot][in_doppler_idx] <= in_power;
                        if (in_doppler_idx == D_W'(M_PULSES - 1)) begin
                            cur_col_r <= in_range_idx;
                            if (int'(in_range_idx) >= (2 * H_R)) begin
                                logic [SLOT_W-1:0] cs;
                                cs          = wrap_slot(int'(wr_slot) - H_R);
                                cut_r       <= in_range_idx - R_W'(H_R);
                                center_slot <= cs;
                                left_slot   <= wrap_slot(int'(cs) - 1);
                                right_slot  <= wrap_slot(int'(cs) + 1);
                                scan_d      <= '0;
                                state       <= ST_ROW_SUM;
                            end else begin
                                wr_slot <= wrap_slot(int'(wr_slot) + 1);
                            end
                        end
                    end
                end

                ST_ROW_SUM: begin
                    row_outer[scan_d] <= row_outer_comb;
                    row_guard[scan_d] <= row_guard_comb;
                    if (scan_d == D_W'(M_PULSES - 1)) begin
                        scan_d    <= '0;
                        prime_k   <= '0;
                        outer_acc <= '0;
                        guard_acc <= '0;
                        state     <= ST_PRIME;
                    end else begin
                        scan_d <= scan_d + D_W'(1);
                    end
                end

                ST_PRIME: begin
                    outer_acc <= outer_acc + {{(ACC_W - ROW_SUM_W){1'b0}}, row_outer[d_prime_idx]};
                    if ((int'(prime_k) >= T_D) && (int'(prime_k) <= (T_D + 2 * G_D))) begin
                        guard_acc <= guard_acc + {{(ACC_W - ROW_SUM_W){1'b0}}, row_guard[d_prime_idx]};
                    end
                    if (prime_k == PRIME_W'(WIN_D - 1)) begin
                        scan_d <= '0;
                        state  <= ST_EVAL;
                    end else begin
                        prime_k <= prime_k + PRIME_W'(1);
                    end
                end

                ST_EVAL: begin
                    if (cfar_hit_comb && (!nms_en || is_local_max_comb)) begin
                        det_valid       <= 1'b1;
                        det_range_bin   <= cut_r;
                        det_doppler_bin <= scan_d;
                        det_cut_power   <= cut_pow_comb;
                        det_noise_est   <= noise_est_comb;
                    end

                    if (scan_d == D_W'(M_PULSES - 1)) begin
                        scan_d <= '0;
                        if (cur_col_r == R_W'(N_RANGE - 1)) begin
                            wr_slot    <= '0;
                            frame_done <= 1'b1;
                        end else begin
                            wr_slot <= wrap_slot(int'(wr_slot) + 1);
                        end
                        state <= ST_INGEST;
                    end else begin
                        outer_acc <= outer_acc
                                     + {{(ACC_W - ROW_SUM_W){1'b0}}, row_outer[d_out_add]}
                                     - {{(ACC_W - ROW_SUM_W){1'b0}}, row_outer[d_out_sub]};
                        guard_acc <= guard_acc
                                     + {{(ACC_W - ROW_SUM_W){1'b0}}, row_guard[d_grd_add]}
                                     - {{(ACC_W - ROW_SUM_W){1'b0}}, row_guard[d_grd_sub]};
                        scan_d    <= scan_d + D_W'(1);
                    end
                end

                default: begin
                    state <= ST_INGEST;
                end
            endcase
        end
    end

    assign in_ready = (state == ST_INGEST);
    assign busy     = (state != ST_INGEST) || (wr_slot != '0);

    // Tie off intentionally truncated bits of noise_prod_comb for clean -Wall lint
    logic unused_ok;
    assign unused_ok = &{1'b0, noise_prod_comb[ACC_W+15:16+POW_W], noise_prod_comb[15:0]};

endmodule
