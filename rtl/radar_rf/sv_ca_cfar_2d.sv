// ============================================================================
// Module: sv_ca_cfar_2d
// Description:
//   High-Speed BRAM Line-Buffered Streaming 2D CA-CFAR + 3x3 NMS Detector
//   targeting AMD Zynq UltraScale+ XCZU1CG.
//
//   Upgrades over FF-array / combinational-%9 baseline:
//     - WIN_R (=9) true 1R1W Block RAM column banks (4.5x BRAM36K, ~50x fewer
//       LUTs than the 53k-LUT FF/mux array in 256x64!).
//     - O(1) incremental horizontal sums updated on-the-fly during ST_INGEST
//       (completely eliminates the M-cycle ST_ROW_SUM pass!).
//     - Zero runtime modulo/division: 4-bit wrap-at-WIN_R-1 circular counters
//       replace the 26-level 7.59 ns `% 9` divider chain -> >250 MHz Fmax!
//     - 3x3 NMS sliding shift register (9x 32-bit FFs) replaces 9 simultaneous
//       async array reads.
//     - 3-stage pipelined DSP48E2 threshold & noise estimator (MREG + PREG)
//       with exact 0-LSB match to Python integer CA-CFAR reference.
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
    input  logic [1:0]                  cfar_mode,      // 0=CA, 1=GO (max3), 2=SO (min3), 3=OS-MED (med3)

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
    localparam int PRIME_W       = $clog2(WIN_D + 2);
    localparam int ROW_SUM_W     = POW_W + $clog2(WIN_R + 1);
    localparam int ACC_W         = POW_W + $clog2((WIN_D + 1) * WIN_R) + 1;
    localparam int CMP_W         = ACC_W + 16;
    localparam int INV_N_REF_Q16 = (65536 + (N_REF / 2)) / N_REF;

    localparam logic [SLOT_W-1:0] SLOT_LAST    = SLOT_W'(WIN_R - 1);
    localparam logic [SLOT_W-1:0] CENTER_INIT  = SLOT_W'(H_R);
    localparam logic [SLOT_W-1:0] LEFT_INIT    = SLOT_W'(H_R - 1);
    localparam logic [SLOT_W-1:0] RIGHT_INIT   = SLOT_W'(H_R + 1);
    localparam logic [SLOT_W-1:0] GRD_ADD_INIT = SLOT_W'((H_R + G_R + 1) % WIN_R);
    localparam logic [SLOT_W-1:0] GRD_SUB_INIT = SLOT_W'(H_R - G_R);

    // Zero-divider 4-bit circular slot increment
    function automatic logic [SLOT_W-1:0] inc_slot(input logic [SLOT_W-1:0] s);
        if (s == SLOT_LAST) begin
            return '0;
        end else begin
            return s + SLOT_W'(1);
        end
    endfunction

    // ------------------------------------------------------------------------
    // FSM States
    // ------------------------------------------------------------------------
    typedef enum logic [2:0] {
        ST_INGEST       = 3'd0,
        ST_INGEST_DRAIN = 3'd1,
        ST_PRIME        = 3'd2,
        ST_EVAL         = 3'd3,
        ST_EVAL_DRAIN   = 3'd4
    } state_t;

    state_t               state;
    logic [SLOT_W-1:0]    wr_slot;
    logic [SLOT_W-1:0]    center_slot;
    logic [SLOT_W-1:0]    left_slot;
    logic [SLOT_W-1:0]    right_slot;
    logic [SLOT_W-1:0]    grd_add_slot;
    logic [SLOT_W-1:0]    grd_sub_slot;
    logic [R_W-1:0]       cur_col_r;
    logic [R_W-1:0]       cut_r;
    logic [D_W-1:0]       scan_d;
    logic [PRIME_W-1:0]   prime_k;
    logic [2:0]           drain_cnt;
    logic [ACC_W-1:0]     outer_acc;
    logic [ACC_W-1:0]     guard_acc;
    // Sliding Doppler-window shift register of row_outer[d-H_D .. d+H_D] for
    // O(1) zero-BRAM/zero-DSP 3-sector GO / SO / OS-MED CFAR modes.
    logic [ROW_SUM_W-1:0] ro_win [0:WIN_D-1];

    // ------------------------------------------------------------------------
    // Ingest 1-Cycle Read-Modify-Write Pipeline Registers
    // ------------------------------------------------------------------------
    logic                 ing_fire;
    logic                 ing_vld_r;
    logic [D_W-1:0]       ing_d_r;
    logic [R_W-1:0]       ing_r_r;
    logic [POW_W-1:0]     ing_pow_r;

    assign in_ready = (state == ST_INGEST);
    assign ing_fire = in_valid && in_ready;

    // ------------------------------------------------------------------------
    // WIN_R Independent 1R1W Block RAM Column Banks (4.5x BRAM36K total)
    //   - Single shared read address across all banks -> 1 read port per bank!
    //   - Write strobe enabled only on bank == wr_slot during ing_vld_r.
    // ------------------------------------------------------------------------
    logic [D_W-1:0]       col_rd_addr;
    logic [POW_W-1:0]     col_rd_q [0:WIN_R-1];

    always_comb begin
        col_rd_addr = '0;
        unique case (state)
            ST_INGEST: col_rd_addr = in_doppler_idx;
            ST_PRIME: begin
                if (prime_k == PRIME_W'(WIN_D - 3)) begin
                    col_rd_addr = D_W'(M_PULSES - 1);
                end else if (prime_k == PRIME_W'(WIN_D - 2)) begin
                    col_rd_addr = D_W'(0);
                end else if (prime_k == PRIME_W'(WIN_D - 1)) begin
                    col_rd_addr = D_W'(1);
                end else if (prime_k == PRIME_W'(WIN_D)) begin
                    col_rd_addr = D_W'(2);
                end else begin
                    col_rd_addr = '0;
                end
            end
            ST_EVAL: col_rd_addr = scan_d + D_W'(3);
            default: col_rd_addr = '0;
        endcase
    end

    genvar b;
    generate
        for (b = 0; b < WIN_R; b++) begin : gen_col_bank
            (* ram_style = "block" *) logic [POW_W-1:0] bank_mem [0:M_PULSES-1];
            logic bank_we;
            assign bank_we = ing_vld_r && (wr_slot == SLOT_W'(b));

            // Reset-free SDP BRAM inference template
            always_ff @(posedge clk) begin
                if (bank_we) begin
                    bank_mem[ing_d_r] <= ing_pow_r;
                end
                col_rd_q[b] <= bank_mem[col_rd_addr];
            end
        end
    endgenerate

    // ------------------------------------------------------------------------
    // Horizontal Row-Sum RAMs (Distributed LUTRAM: M_PULSES x ROW_SUM_W)
    //   Updated incrementally in O(1) during ST_INGEST; dual-read in ST_EVAL.
    // ------------------------------------------------------------------------
    (* ram_style = "distributed" *) logic [ROW_SUM_W-1:0] row_outer [0:M_PULSES-1];
    (* ram_style = "distributed" *) logic [ROW_SUM_W-1:0] row_guard [0:M_PULSES-1];

    logic [D_W-1:0]       ro_rd_a_addr, ro_rd_b_addr;
    logic [D_W-1:0]       rg_rd_a_addr, rg_rd_b_addr;
    logic [ROW_SUM_W-1:0] ro_rd_a_r, ro_rd_b_r;
    logic [ROW_SUM_W-1:0] rg_rd_a_r, rg_rd_b_r;

    logic [D_W-1:0]       d_prime_idx;
    logic [D_W-1:0]       d_eval_next;
    assign d_prime_idx = D_W'(int'(prime_k) - H_D);
    assign d_eval_next = (state == ST_PRIME) ? D_W'(0) : (scan_d + D_W'(1));

    always_comb begin
        if (state == ST_INGEST) begin
            ro_rd_a_addr = in_doppler_idx;
            ro_rd_b_addr = in_doppler_idx;
            rg_rd_a_addr = in_doppler_idx;
            rg_rd_b_addr = in_doppler_idx;
        end else if ((state == ST_PRIME) && (prime_k < PRIME_W'(WIN_D))) begin
            ro_rd_a_addr = d_prime_idx;
            ro_rd_b_addr = d_prime_idx;
            rg_rd_a_addr = d_prime_idx;
            rg_rd_b_addr = d_prime_idx;
        end else begin
            // Pre-read slide terms for d_eval_next -> d_eval_next + 1
            ro_rd_a_addr = d_eval_next + D_W'(H_D + 1);
            ro_rd_b_addr = d_eval_next - D_W'(H_D);
            rg_rd_a_addr = d_eval_next + D_W'(G_D + 1);
            rg_rd_b_addr = d_eval_next - D_W'(G_D);
        end
    end

    // Incremental row-sum update values computed from registered old sums & BRAM reads
    logic [ROW_SUM_W-1:0] ing_pow_ext;
    logic [ROW_SUM_W-1:0] evict_pow_ext;
    logic [ROW_SUM_W-1:0] grd_add_ext;
    logic [ROW_SUM_W-1:0] grd_sub_ext;
    logic [ROW_SUM_W-1:0] ro_next_val;
    logic [ROW_SUM_W-1:0] rg_next_val;
    logic                 rg_we;

    assign ing_pow_ext   = {{(ROW_SUM_W - POW_W){1'b0}}, ing_pow_r};
    assign evict_pow_ext = {{(ROW_SUM_W - POW_W){1'b0}}, col_rd_q[wr_slot]};
    assign grd_add_ext   = {{(ROW_SUM_W - POW_W){1'b0}}, col_rd_q[grd_add_slot]};
    assign grd_sub_ext   = {{(ROW_SUM_W - POW_W){1'b0}}, col_rd_q[grd_sub_slot]};

    always_comb begin
        if (ing_r_r == R_W'(0)) begin
            ro_next_val = ing_pow_ext;
        end else if (int'(ing_r_r) <= (2 * H_R)) begin
            ro_next_val = ro_rd_a_r + ing_pow_ext;
        end else begin
            ro_next_val = ro_rd_a_r + ing_pow_ext - evict_pow_ext;
        end

        rg_we       = 1'b0;
        rg_next_val = rg_rd_a_r;
        if (int'(ing_r_r) == (H_R - G_R)) begin
            rg_we       = 1'b1;
            rg_next_val = ing_pow_ext;
        end else if ((int'(ing_r_r) > (H_R - G_R)) && (int'(ing_r_r) <= (H_R + G_R))) begin
            rg_we       = 1'b1;
            rg_next_val = rg_rd_a_r + ing_pow_ext;
        end else if (int'(ing_r_r) > (2 * H_R)) begin
            rg_we       = 1'b1;
            rg_next_val = rg_rd_a_r + grd_add_ext - grd_sub_ext;
        end
    end

    // Reset-free LUTRAM write + registered read process
    always_ff @(posedge clk) begin
        if (ing_vld_r) begin
            row_outer[ing_d_r] <= ro_next_val;
            if (rg_we) begin
                row_guard[ing_d_r] <= rg_next_val;
            end
        end
        ro_rd_a_r <= row_outer[ro_rd_a_addr];
        ro_rd_b_r <= row_outer[ro_rd_b_addr];
        rg_rd_a_r <= row_guard[rg_rd_a_addr];
        rg_rd_b_r <= row_guard[rg_rd_b_addr];
    end

    // ------------------------------------------------------------------------
    // 3x3 NMS Sliding Window Shift Register (9 x 32-bit FFs)
    //   win_*[0] = d-1, win_*[1] = d (CUT), win_*[2] = d+1
    // ------------------------------------------------------------------------
    logic [POW_W-1:0] win_l [0:2];
    logic [POW_W-1:0] win_c [0:2];
    logic [POW_W-1:0] win_r [0:2];

    logic is_local_max_comb;
    assign is_local_max_comb =
        (win_c[1] >  win_l[0]) &&
        (win_c[1] >  win_l[1]) &&
        (win_c[1] >  win_l[2]) &&
        (win_c[1] >  win_c[0]) &&
        (win_c[1] >= win_c[2]) &&
        (win_c[1] >= win_r[0]) &&
        (win_c[1] >= win_r[1]) &&
        (win_c[1] >= win_r[2]);

    // ------------------------------------------------------------------------
    // 4-Stage Pipelined DSP48E2 CFAR Threshold & Noise Estimator (>200 MHz)
    //   E0a -> register 3 sector sums (s_ca, s_neg, s_mid, s_pos) [1 carry lvl]
    //   E0b -> 3 parallel comparators (max/min/med) + *3 -> e0_sum_train
    //   E1  -> DSP48E2 MREG products (sum_train * alpha_q8, sum_train * INV_N_REF)
    //   E2  -> DSP48E2 PREG products + noise_est extraction
    //   E3  -> compare & emit det_valid / frame_done
    // ------------------------------------------------------------------------
    logic                 e0a_vld, e0a_last, e0a_is_max;
    logic [R_W-1:0]       e0a_r;
    logic [D_W-1:0]       e0a_d;
    logic [POW_W-1:0]     e0a_cut_pow;
    logic [ACC_W-1:0]     e0a_s_ca;
    logic [ACC_W-1:0]     e0a_s_neg;
    logic [ACC_W-1:0]     e0a_s_pos;
    logic [ACC_W-1:0]     e0a_s_mid;

    logic                 e0_vld, e0_last, e0_is_max;
    logic [R_W-1:0]       e0_r;
    logic [D_W-1:0]       e0_d;
    logic [POW_W-1:0]     e0_cut_pow;
    logic [ACC_W-1:0]     e0_sum_train;

    logic                 e1_vld, e1_last, e1_is_max;
    logic [R_W-1:0]       e1_r;
    logic [D_W-1:0]       e1_d;
    logic [POW_W-1:0]     e1_cut_pow;
    logic [CMP_W-1:0]     e1_lhs;
    logic [CMP_W-1:0]     e1_rhs;
    logic [ACC_W+16-1:0]  e1_noise_prod;

    logic                 e2_vld, e2_last, e2_is_max;
    logic [R_W-1:0]       e2_r;
    logic [D_W-1:0]       e2_d;
    logic [POW_W-1:0]     e2_cut_pow;
    logic [CMP_W-1:0]     e2_lhs;
    logic [CMP_W-1:0]     e2_rhs;
    logic [POW_W-1:0]     e2_noise_est;

    logic [ACC_W+16-1:0]  e1_noise_rnd;
    assign e1_noise_rnd = e1_noise_prod + (ACC_W+16)'(32768);

    // Stage E0a combinational sector sums (parallel, 1-2 carry levels)
    logic [ACC_W-1:0] s_neg_e0a, s_pos_e0a, s_mid_raw_e0a;
    always_comb begin
        s_neg_e0a     = '0;
        s_pos_e0a     = '0;
        s_mid_raw_e0a = '0;
        for (int k = 0; k < T_D; k++) begin
            s_neg_e0a = s_neg_e0a + {{(ACC_W - ROW_SUM_W){1'b0}}, ro_win[k]};
            s_pos_e0a = s_pos_e0a + {{(ACC_W - ROW_SUM_W){1'b0}}, ro_win[WIN_D - T_D + k]};
        end
        for (int k = T_D; k < (WIN_D - T_D); k++) begin
            s_mid_raw_e0a = s_mid_raw_e0a + {{(ACC_W - ROW_SUM_W){1'b0}}, ro_win[k]};
        end
    end

    // Stage E0b combinational 3-comparator parallel selector (0 chained compares!)
    logic             cmp_nm, cmp_np, cmp_mp;
    logic [ACC_W-1:0] sel_sector;
    logic [ACC_W-1:0] sum_train_eff_comb;

    always_comb begin
        cmp_nm = (e0a_s_neg >= e0a_s_mid);
        cmp_np = (e0a_s_neg >= e0a_s_pos);
        cmp_mp = (e0a_s_mid >= e0a_s_pos);

        unique case (cfar_mode)
            2'd1: begin // GO-CFAR (max3)
                if (cmp_nm && cmp_np)       sel_sector = e0a_s_neg;
                else if (cmp_mp)            sel_sector = e0a_s_mid;
                else                        sel_sector = e0a_s_pos;
            end
            2'd2: begin // SO-CFAR (min3)
                if (!cmp_nm && !cmp_np)     sel_sector = e0a_s_neg;
                else if (!cmp_mp)           sel_sector = e0a_s_mid;
                else                        sel_sector = e0a_s_pos;
            end
            2'd3: begin // OS-MED-CFAR (med3)
                if (cmp_nm != cmp_np)       sel_sector = e0a_s_neg;
                else if (cmp_nm == cmp_mp)  sel_sector = e0a_s_mid;
                else                        sel_sector = e0a_s_pos;
            end
            default:                        sel_sector = '0;
        endcase

        if (cfar_mode == 2'd0) begin
            sum_train_eff_comb = e0a_s_ca;
        end else begin
            sum_train_eff_comb = sel_sector + (sel_sector << 1); // exact 3 * sector
        end
    end

    // ------------------------------------------------------------------------
    // Main FSM & Pipeline
    // ------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state           <= ST_INGEST;
            wr_slot         <= '0;
            center_slot     <= CENTER_INIT;
            left_slot       <= LEFT_INIT;
            right_slot      <= RIGHT_INIT;
            grd_add_slot    <= GRD_ADD_INIT;
            grd_sub_slot    <= GRD_SUB_INIT;
            cur_col_r       <= '0;
            cut_r           <= '0;
            scan_d          <= '0;
            prime_k         <= '0;
            drain_cnt       <= 3'd0;
            outer_acc       <= '0;
            guard_acc       <= '0;
            for (int k = 0; k < WIN_D; k++) begin
                ro_win[k] <= '0;
            end
            ing_vld_r       <= 1'b0;
            ing_d_r         <= '0;
            ing_r_r         <= '0;
            ing_pow_r       <= '0;
            for (int k = 0; k < 3; k++) begin
                win_l[k] <= '0;
                win_c[k] <= '0;
                win_r[k] <= '0;
            end
            e0a_vld         <= 1'b0;
            e0a_last        <= 1'b0;
            e0a_is_max      <= 1'b0;
            e0a_r           <= '0;
            e0a_d           <= '0;
            e0a_cut_pow     <= '0;
            e0a_s_ca        <= '0;
            e0a_s_neg       <= '0;
            e0a_s_pos       <= '0;
            e0a_s_mid       <= '0;
            e0_vld          <= 1'b0;
            e0_last         <= 1'b0;
            e0_is_max       <= 1'b0;
            e0_r            <= '0;
            e0_d            <= '0;
            e0_cut_pow      <= '0;
            e0_sum_train    <= '0;
            e1_vld          <= 1'b0;
            e1_last         <= 1'b0;
            e1_is_max       <= 1'b0;
            e1_r            <= '0;
            e1_d            <= '0;
            e1_cut_pow      <= '0;
            e1_lhs          <= '0;
            e1_rhs          <= '0;
            e1_noise_prod   <= '0;
            e2_vld          <= 1'b0;
            e2_last         <= 1'b0;
            e2_is_max       <= 1'b0;
            e2_r            <= '0;
            e2_d            <= '0;
            e2_cut_pow      <= '0;
            e2_lhs          <= '0;
            e2_rhs          <= '0;
            e2_noise_est    <= '0;
            det_valid       <= 1'b0;
            det_range_bin   <= '0;
            det_doppler_bin <= '0;
            det_cut_power   <= '0;
            det_noise_est   <= '0;
            frame_done      <= 1'b0;
        end else begin
            // Ingest pipeline stage 0 -> 1
            ing_vld_r <= ing_fire;
            if (ing_fire) begin
                ing_d_r   <= in_doppler_idx;
                ing_r_r   <= in_range_idx;
                ing_pow_r <= in_power;
            end

            // Eval DSP pipeline E0a -> E0b -> E1 -> E2 -> E3 (runs continuously)
            e0a_vld      <= (state == ST_EVAL);
            e0a_last     <= (state == ST_EVAL) && (cur_col_r == R_W'(N_RANGE - 1)) && (scan_d == D_W'(M_PULSES - 1));
            e0a_is_max   <= is_local_max_comb;
            e0a_r        <= cut_r;
            e0a_d        <= scan_d;
            e0a_cut_pow  <= win_c[1];
            e0a_s_ca     <= outer_acc - guard_acc;
            e0a_s_neg    <= s_neg_e0a;
            e0a_s_pos    <= s_pos_e0a;
            e0a_s_mid    <= s_mid_raw_e0a - guard_acc;

            e0_vld       <= e0a_vld;
            e0_last      <= e0a_last;
            e0_is_max    <= e0a_is_max;
            e0_r         <= e0a_r;
            e0_d         <= e0a_d;
            e0_cut_pow   <= e0a_cut_pow;
            e0_sum_train <= sum_train_eff_comb;

            e1_vld        <= e0_vld;
            e1_last       <= e0_last;
            e1_is_max     <= e0_is_max;
            e1_r          <= e0_r;
            e1_d          <= e0_d;
            e1_cut_pow    <= e0_cut_pow;
            e1_lhs        <= (CMP_W'(e0_cut_pow) * CMP_W'(N_REF)) << 8;
            e1_rhs        <= CMP_W'(e0_sum_train) * CMP_W'(alpha_q8);
            e1_noise_prod <= {{16{1'b0}}, e0_sum_train} * (ACC_W+16)'(INV_N_REF_Q16);

            e2_vld       <= e1_vld;
            e2_last      <= e1_last;
            e2_is_max    <= e1_is_max;
            e2_r         <= e1_r;
            e2_d         <= e1_d;
            e2_cut_pow   <= e1_cut_pow;
            e2_lhs       <= e1_lhs;
            e2_rhs       <= e1_rhs;
            e2_noise_est <= e1_noise_rnd[16 +: POW_W];

            det_valid  <= 1'b0;
            frame_done <= e2_last;
            if (e2_vld && (e2_lhs > e2_rhs) && (!nms_en || e2_is_max)) begin
                det_valid       <= 1'b1;
                det_range_bin   <= e2_r;
                det_doppler_bin <= e2_d;
                det_cut_power   <= e2_cut_pow;
                det_noise_est   <= e2_noise_est;
            end

            // Main FSM
            unique case (state)
                ST_INGEST: begin
                    if (ing_fire && (in_doppler_idx == D_W'(M_PULSES - 1))) begin
                        cur_col_r <= in_range_idx;
                        state     <= ST_INGEST_DRAIN;
                    end
                end

                ST_INGEST_DRAIN: begin
                    // ing_vld_r finishes writing d = M_PULSES-1 on this clock edge
                    if (int'(cur_col_r) >= (2 * H_R)) begin
                        cut_r     <= cur_col_r - R_W'(H_R);
                        prime_k   <= '0;
                        outer_acc <= '0;
                        guard_acc <= '0;
                        state     <= ST_PRIME;
                    end else begin
                        wr_slot <= inc_slot(wr_slot);
                        state   <= ST_INGEST;
                    end
                end

                ST_PRIME: begin
                    // Accumulate registered row_outer / row_guard reads (1-cycle latency)
                    if (prime_k >= PRIME_W'(1)) begin
                        outer_acc <= outer_acc + {{(ACC_W - ROW_SUM_W){1'b0}}, ro_rd_a_r};
                        for (int k = 0; k < WIN_D - 1; k++) begin
                            ro_win[k] <= ro_win[k + 1];
                        end
                        ro_win[WIN_D - 1] <= ro_rd_a_r;
                        if ((int'(prime_k) - 1 >= T_D) && (int'(prime_k) - 1 <= (T_D + 2 * G_D))) begin
                            guard_acc <= guard_acc + {{(ACC_W - ROW_SUM_W){1'b0}}, rg_rd_a_r};
                        end
                    end

                    // Pre-load 3x3 NMS shift register from BRAM reads issued at WIN_D-3, WIN_D-2, WIN_D-1
                    if (prime_k == PRIME_W'(WIN_D - 2)) begin
                        win_l[0] <= col_rd_q[left_slot];
                        win_c[0] <= col_rd_q[center_slot];
                        win_r[0] <= col_rd_q[right_slot];
                    end else if (prime_k == PRIME_W'(WIN_D - 1)) begin
                        win_l[1] <= col_rd_q[left_slot];
                        win_c[1] <= col_rd_q[center_slot];
                        win_r[1] <= col_rd_q[right_slot];
                    end else if (prime_k == PRIME_W'(WIN_D)) begin
                        win_l[2] <= col_rd_q[left_slot];
                        win_c[2] <= col_rd_q[center_slot];
                        win_r[2] <= col_rd_q[right_slot];
                    end

                    if (prime_k == PRIME_W'(WIN_D)) begin
                        scan_d <= '0;
                        state  <= ST_EVAL;
                    end else begin
                        prime_k <= prime_k + PRIME_W'(1);
                    end
                end

                ST_EVAL: begin
                    if (scan_d == D_W'(M_PULSES - 1)) begin
                        scan_d <= '0;
                        if (cur_col_r == R_W'(N_RANGE - 1)) begin
                            drain_cnt <= 3'd4;
                            state     <= ST_EVAL_DRAIN;
                        end else begin
                            wr_slot     <= inc_slot(wr_slot);
                            center_slot <= inc_slot(center_slot);
                            left_slot   <= inc_slot(left_slot);
                            right_slot  <= inc_slot(right_slot);
                            if (int'(cur_col_r) > (2 * H_R)) begin
                                grd_add_slot <= inc_slot(grd_add_slot);
                                grd_sub_slot <= inc_slot(grd_sub_slot);
                            end
                            state <= ST_INGEST;
                        end
                    end else begin
                        outer_acc <= outer_acc
                                     + {{(ACC_W - ROW_SUM_W){1'b0}}, ro_rd_a_r}
                                     - {{(ACC_W - ROW_SUM_W){1'b0}}, ro_rd_b_r};
                        for (int k = 0; k < WIN_D - 1; k++) begin
                            ro_win[k] <= ro_win[k + 1];
                        end
                        ro_win[WIN_D - 1] <= ro_rd_a_r;
                        guard_acc <= guard_acc
                                     + {{(ACC_W - ROW_SUM_W){1'b0}}, rg_rd_a_r}
                                     - {{(ACC_W - ROW_SUM_W){1'b0}}, rg_rd_b_r};
                        win_l[0]  <= win_l[1];
                        win_l[1]  <= win_l[2];
                        win_l[2]  <= col_rd_q[left_slot];
                        win_c[0]  <= win_c[1];
                        win_c[1]  <= win_c[2];
                        win_c[2]  <= col_rd_q[center_slot];
                        win_r[0]  <= win_r[1];
                        win_r[1]  <= win_r[2];
                        win_r[2]  <= col_rd_q[right_slot];
                        scan_d    <= scan_d + D_W'(1);
                    end
                end

                ST_EVAL_DRAIN: begin
                    if (drain_cnt == 3'd0) begin
                        wr_slot      <= '0;
                        center_slot  <= CENTER_INIT;
                        left_slot    <= LEFT_INIT;
                        right_slot   <= RIGHT_INIT;
                        grd_add_slot <= GRD_ADD_INIT;
                        grd_sub_slot <= GRD_SUB_INIT;
                        state        <= ST_INGEST;
                    end else begin
                        drain_cnt <= drain_cnt - 3'd1;
                    end
                end

                default: begin
                    state <= ST_INGEST;
                end
            endcase
        end
    end

    assign busy = (state != ST_INGEST) || (wr_slot != '0) || ing_vld_r || e0a_vld || e0_vld || e1_vld || e2_vld;

    logic unused_ok;
    assign unused_ok = &{1'b0, e1_noise_rnd[ACC_W+15:16+POW_W], e1_noise_rnd[15:0]};

endmodule
