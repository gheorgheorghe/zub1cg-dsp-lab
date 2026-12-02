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
//   - BRAM-friendly streaming line-buffer architecture: stores WIN_R = 2*H_R+1
//     independent single-port synchronous BRAM banks (1 RAMB18E2 per bank for
//     M_PULSES <= 512) + a 3x3 sliding register window for NMS (zero multi-port
//     FF/mux explosion on XCZU1CG).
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

    // ------------------------------------------------------------------------
    // WIN_R independent synchronous single-port BRAM column banks (1 RAMB18 each)
    // Shared single read/write Doppler address col_addr eliminates FF/mux bloat.
    // ------------------------------------------------------------------------
    logic [D_W-1:0]   col_addr;
    logic [WIN_R-1:0] col_we;
    logic [POW_W-1:0] col_rd [0:WIN_R-1];

    genvar gs_bank;
    generate
        for (gs_bank = 0; gs_bank < WIN_R; gs_bank++) begin : gen_col_bank
            (* ram_style = "block" *) logic [POW_W-1:0] bank_mem [0:M_PULSES-1];
            always_ff @(posedge clk) begin
                if (col_we[gs_bank]) begin
                    bank_mem[col_addr] <= in_power;
                end
                col_rd[gs_bank] <= bank_mem[col_addr];
            end
        end
    endgenerate

    // Compact distributed RAMs for 1D Doppler row-sum prefix/sliding box sums
    (* ram_style = "distributed" *) logic [ROW_SUM_W-1:0] row_outer [0:M_PULSES-1];
    (* ram_style = "distributed" *) logic [ROW_SUM_W-1:0] row_guard [0:M_PULSES-1];

    // Helper: wrap slot index modulo WIN_R
    function automatic logic [SLOT_W-1:0] wrap_slot(input int idx);
        int m;
        m = idx % WIN_R;
        if (m < 0) m = m + WIN_R;
        return SLOT_W'(m);
    endfunction

    typedef enum logic [2:0] {
        ST_INGEST  = 3'd0,
        ST_ROW_RD  = 3'd1,
        ST_ROW_SUM = 3'd2,
        ST_PRIME   = 3'd3,
        ST_NMS_PRE = 3'd4,
        ST_EVAL    = 3'd5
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
    logic [1:0]           pre_k;
    logic [ACC_W-1:0]     outer_acc;
    logic [ACC_W-1:0]     guard_acc;

    // 3x3 sliding register window for zero-mux NMS: [0]=left, [1]=center, [2]=right
    logic [POW_W-1:0]     w_prev [0:2];
    logic [POW_W-1:0]     w_cur  [0:2];
    logic [POW_W-1:0]     w_next [0:2];

    // BRAM column address & write-enable generator
    always_comb begin
        col_we   = '0;
        col_addr = '0;

        unique case (state)
            ST_INGEST: begin
                col_addr = in_doppler_idx;
                if (in_valid) begin
                    col_we[wr_slot] = 1'b1;
                end
            end
            ST_ROW_RD: begin
                col_addr = '0;
            end
            ST_ROW_SUM: begin
                col_addr = scan_d + D_W'(1);
            end
            ST_NMS_PRE: begin
                unique case (pre_k)
                    2'd0: col_addr = D_W'(M_PULSES - 1);
                    2'd1: col_addr = D_W'(0);
                    2'd2: col_addr = D_W'(1);
                    2'd3: col_addr = D_W'(2);
                endcase
            end
            ST_EVAL: begin
                col_addr = scan_d + D_W'(3);
            end
            default: begin
                col_addr = '0;
            end
        endcase
    end

    // Combinational horizontal sums across registered BRAM outputs col_rd[0..WIN_R-1]
    logic [ROW_SUM_W-1:0] row_outer_comb;
    logic [ROW_SUM_W-1:0] row_guard_comb;

    always_comb begin
        row_outer_comb = '0;
        row_guard_comb = '0;
        for (int s = 0; s < WIN_R; s++) begin
            row_outer_comb = row_outer_comb + {{(ROW_SUM_W - POW_W){1'b0}}, col_rd[s]};
        end
        for (int dr = -G_R; dr <= G_R; dr++) begin
            logic [SLOT_W-1:0] gs;
            gs = wrap_slot(int'(center_slot) + dr);
            row_guard_comb = row_guard_comb + {{(ROW_SUM_W - POW_W){1'b0}}, col_rd[gs]};
        end
    end

    // Selected 3-column slice (left, center, right) from current BRAM read row
    logic [POW_W-1:0] rd_left_comb;
    logic [POW_W-1:0] rd_center_comb;
    logic [POW_W-1:0] rd_right_comb;

    assign rd_left_comb   = col_rd[left_slot];
    assign rd_center_comb = col_rd[center_slot];
    assign rd_right_comb  = col_rd[right_slot];

    // Combinational CFAR threshold & 3x3 NMS evaluation for (cut_r, scan_d)
    logic [ACC_W-1:0]     sum_train_comb;
    logic [POW_W-1:0]     cut_pow_comb;
    logic [CMP_W-1:0]     lhs_comb;
    logic [CMP_W-1:0]     rhs_comb;
    logic [ACC_W+16-1:0]  noise_prod_comb;
    logic [POW_W-1:0]     noise_est_comb;
    logic                 cfar_hit_comb;
    logic                 is_local_max_comb;
    logic [D_W-1:0]       d_prime_idx;
    logic [D_W-1:0]       d_out_sub, d_out_add, d_grd_sub, d_grd_add;

    always_comb begin
        sum_train_comb  = outer_acc - guard_acc;
        cut_pow_comb    = w_cur[1];

        // Exact division-free threshold: (CUT * N_REF) << 8 > sum_train * alpha_q8
        lhs_comb        = (CMP_W'(cut_pow_comb) * CMP_W'(N_REF)) << 8;
        rhs_comb        = CMP_W'(sum_train_comb) * CMP_W'(alpha_q8);
        cfar_hit_comb   = (lhs_comb > rhs_comb);

        // Fixed-point reciprocal estimate of mean training noise power
        noise_prod_comb = ({{16{1'b0}}, sum_train_comb} * (ACC_W+16)'(INV_N_REF_Q16)) + (ACC_W+16)'(32768);
        noise_est_comb  = noise_prod_comb[16 +: POW_W];

        // Circular Doppler indices (power-of-2 wrap)
        d_prime_idx     = D_W'(int'(prime_k) - H_D);
        d_out_sub       = scan_d - D_W'(H_D);
        d_out_add       = scan_d + D_W'(H_D + 1);
        d_grd_sub       = scan_d - D_W'(G_D);
        d_grd_add       = scan_d + D_W'(G_D + 1);

        // 3x3 local maximum from shift registers with deterministic tie-breaking
        is_local_max_comb =
            (cut_pow_comb >  w_prev[0]) &&
            (cut_pow_comb >  w_cur[0])  &&
            (cut_pow_comb >  w_next[0]) &&
            (cut_pow_comb >  w_prev[1]) &&
            (cut_pow_comb >= w_next[1]) &&
            (cut_pow_comb >= w_prev[2]) &&
            (cut_pow_comb >= w_cur[2])  &&
            (cut_pow_comb >= w_next[2]);
    end

    // Synchronous write to row_outer / row_guard distributed RAMs (no reset)
    always_ff @(posedge clk) begin
        if (state == ST_ROW_SUM) begin
            row_outer[scan_d] <= row_outer_comb;
            row_guard[scan_d] <= row_guard_comb;
        end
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
            pre_k           <= '0;
            outer_acc       <= '0;
            guard_acc       <= '0;
            det_valid       <= 1'b0;
            det_range_bin   <= '0;
            det_doppler_bin <= '0;
            det_cut_power   <= '0;
            det_noise_est   <= '0;
            frame_done      <= 1'b0;
            for (int i = 0; i < 3; i++) begin
                w_prev[i] <= '0;
                w_cur[i]  <= '0;
                w_next[i] <= '0;
            end
        end else begin
            det_valid  <= 1'b0;
            frame_done <= 1'b0;

            unique case (state)
                ST_INGEST: begin
                    if (in_valid) begin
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
                                state       <= ST_ROW_RD;
                            end else begin
                                wr_slot <= wrap_slot(int'(wr_slot) + 1);
                            end
                        end
                    end
                end

                ST_ROW_RD: begin
                    // 1-cycle BRAM read latency for row 0
                    scan_d <= '0;
                    state  <= ST_ROW_SUM;
                end

                ST_ROW_SUM: begin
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
                        pre_k <= 2'd0;
                        state <= ST_NMS_PRE;
                    end else begin
                        prime_k <= prime_k + PRIME_W'(1);
                    end
                end

                ST_NMS_PRE: begin
                    unique case (pre_k)
                        2'd0: begin
                            // Issued col_addr = M_PULSES - 1
                            pre_k <= 2'd1;
                        end
                        2'd1: begin
                            // col_rd holds row M_PULSES - 1; issued col_addr = 0
                            w_prev[0] <= rd_left_comb;
                            w_prev[1] <= rd_center_comb;
                            w_prev[2] <= rd_right_comb;
                            pre_k     <= 2'd2;
                        end
                        2'd2: begin
                            // col_rd holds row 0; issued col_addr = 1
                            w_cur[0] <= rd_left_comb;
                            w_cur[1] <= rd_center_comb;
                            w_cur[2] <= rd_right_comb;
                            pre_k    <= 2'd3;
                        end
                        2'd3: begin
                            // col_rd holds row 1; issued col_addr = 2
                            w_next[0] <= rd_left_comb;
                            w_next[1] <= rd_center_comb;
                            w_next[2] <= rd_right_comb;
                            scan_d    <= '0;
                            state     <= ST_EVAL;
                        end
                    endcase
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
                        // Shift 3x3 NMS window down by 1 Doppler bin using registered col_rd
                        for (int i = 0; i < 3; i++) begin
                            w_prev[i] <= w_cur[i];
                            w_cur[i]  <= w_next[i];
                        end
                        w_next[0] <= rd_left_comb;
                        w_next[1] <= rd_center_comb;
                        w_next[2] <= rd_right_comb;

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
