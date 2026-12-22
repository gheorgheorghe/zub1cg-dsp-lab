// ============================================================================
// Module: mems_hil_axis_wrap
// Description:
//   Stage 1 ZUBoard 1CG Top-Level Slot with 3-Axis Parallel DRG Triad Mode:
//     - 3x parallel lockstep mems_hil_top cores (Axis 0=X, Axis 1=Y, Axis 2=Z)
//       using ~174/216 DSP48E2 (80.6%) at 200 MHz pl_clk0 (6.25 MHz/axis Turbo
//       at tick_div=32, 18.75 MHz aggregate 2-DOF CVG ticks/sec!).
//     - 100% backwards-compatible Stage 1 v4 AXI4-Lite register map (0x5A55_0104):
//         CTRL[10]    = notch_2f0_en (1 = zero-DSP 4-tap 22 kHz comb notch on DX/DY telemetry)
//         CTRL[12]    = triad_en (0 = legacy 8-word Axis 0; 1 = 24-word 3-axis)
//         CTRL[14:13] = axis_sel (0=X, 1=Y, 2=Z, 3=Broadcast write to all 3 axes)
//         STATUS[15:8]= 8'd3 (hardware core count = 3 axes)
//     - Decimated AXI4-Stream telemetry framer -> AXI-DMA S2MM:
//         triad_en=0: 8 words/frame  (Axis 0: DX, DY, SX, SY, PLL, AGC, CLQ, FTR)
//         triad_en=1: 24 words/frame (Axis 0 [0..7], Axis 1 [8..15], Axis 2 [16..23])
//     - Optional MM2S live rate stimulus (stream_rate_en=1):
//         triad_en=0: 1 word/frame  (Omega_x)
//         triad_en=1: 3 words/frame (Omega_x, Omega_y, Omega_z)
// ============================================================================
`timescale 1ns / 1ps

module mems_hil_axis_wrap #(
    parameter int TICK_DIV = 100 // Default 1x real-time divider (override to 200 @ 200 MHz)
) (
    input  logic        aclk,
    input  logic        aresetn,

    // AXI4-Lite Slave (256-byte address space)
    input  logic [7:0]  s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,
    input  logic [7:0]  s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,

    // AXI4-Stream Slave (from AXI-DMA MM2S: optional live rate stimulus stream)
    input  logic [31:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,

    // AXI4-Stream Master (to AXI-DMA S2MM: 8-word or 24-word telemetry frames)
    output logic [31:0] m_axis_tdata,
    output logic        m_axis_tvalid,
    input  logic        m_axis_tready,
    output logic        m_axis_tlast
);

    localparam logic [31:0] VERSION_ID  = 32'h5A55_0104; // Backwards-compatible Stage 1 v4 ID (STATUS[15:8]=3 -> Triad)
    localparam int          NUM_RW_REGS = 48;            // Byte offsets 0x00 .. 0xBC
    localparam int          NUM_AXES    = 3;

    // Shared register bank (for shared fields & axis-0 shadow)
    logic [31:0] rw_regs [0:NUM_RW_REGS-1];

    // Per-axis independent register banks (Axis 0=X, Axis 1=Y, Axis 2=Z)
    logic [31:0] ax_base_freq    [0:NUM_AXES-1]; // 0x0C (idx 3)
    logic [31:0] ax_plant_lo_hi  [0:NUM_AXES-1][0:17]; // 0x54..0x98 (idx 21..38)
    logic [31:0] ax_noise_seed   [0:NUM_AXES-1]; // 0xA8 (idx 42)
    logic [31:0] ax_drive_phi    [0:NUM_AXES-1]; // 0xB0 (idx 44)

    // 1-cycle per-axis write fanout pipeline (eliminates cross-chip wr_pend_data fanout at 250 MHz)
    logic [NUM_AXES-1:0] ax_wr_en_r;
    logic [5:0]          ax_wr_idx_r  [0:NUM_AXES-1];
    logic [31:0]         ax_wr_data_r [0:NUM_AXES-1];
    logic [3:0]          ax_wr_strb_r [0:NUM_AXES-1];

    // ------------------------------------------------------------------------
    // 1. AXI4-Lite Slave via Reusable sv_axil_slave_if (PIPE_WR=1 breaks
    //    3-axis register fanout cleanly for 200+ MHz timing closure)
    // ------------------------------------------------------------------------
    logic        bus_wr_en;
    logic [7:0]  bus_wr_addr;
    logic [31:0] bus_wr_data;
    logic [3:0]  bus_wr_strb;
    logic        bus_rd_en;
    logic [7:0]  bus_rd_addr;
    logic [31:0] bus_rd_data;
    logic [31:0] bus_rd_data_r;

    sv_axil_slave_if #(
        .ADDR_W  (8),
        .PIPE_WR (1'b1),
        .PIPE_RD (1'b1)
    ) u_axil_if (
        .aclk          (aclk),
        .aresetn       (aresetn),
        .s_axi_awaddr  (s_axi_awaddr),
        .s_axi_awvalid (s_axi_awvalid),
        .s_axi_awready (s_axi_awready),
        .s_axi_wdata   (s_axi_wdata),
        .s_axi_wstrb   (s_axi_wstrb),
        .s_axi_wvalid  (s_axi_wvalid),
        .s_axi_wready  (s_axi_wready),
        .s_axi_bresp   (s_axi_bresp),
        .s_axi_bvalid  (s_axi_bvalid),
        .s_axi_bready  (s_axi_bready),
        .s_axi_araddr  (s_axi_araddr),
        .s_axi_arvalid (s_axi_arvalid),
        .s_axi_arready (s_axi_arready),
        .s_axi_rdata   (s_axi_rdata),
        .s_axi_rresp   (s_axi_rresp),
        .s_axi_rvalid  (s_axi_rvalid),
        .s_axi_rready  (s_axi_rready),
        .wr_en         (bus_wr_en),
        .wr_addr       (bus_wr_addr),
        .wr_data       (bus_wr_data),
        .wr_strb       (bus_wr_strb),
        .rd_en         (bus_rd_en),
        .rd_addr       (bus_rd_addr),
        .rd_data       (bus_rd_data_r)
    );

    logic [5:0] wr_idx;
    assign wr_idx = bus_wr_addr[7:2];

    logic        triad_en;
    logic [1:0]  axis_sel;
    logic [1:0]  rd_axis;
    assign triad_en = rw_regs[0][12];
    assign axis_sel = rw_regs[0][14:13];
    assign rd_axis  = (axis_sel == 2'b11) ? 2'd0 : axis_sel;

    // Per-axis auto-clearing load strobes
    logic [NUM_AXES-1:0] state_load_pulse;
    logic [NUM_AXES-1:0] pi_load_pulse;
    logic                tcn_manual_step_pulse;
    logic                tcn_rst_pulse;

    // On-chip INT8 Dilated Causal TCN Thermal-Hysteresis Compensator signals
    logic                pl_tcn_en;
    logic                pl_tcn_temp_ovr_en;
    logic [1:0]          pl_tcn_fs_shift;
    logic signed [31:0]  tcn_bias_mdph;
    logic signed [31:0]  tcn_bias_raw_mdph;
    logic signed [15:0]  tcn_temp_dT_q8;
    logic                tcn_busy;
    logic                tcn_valid;
    logic [15:0]         tcn_step_cnt;
    assign pl_tcn_en          = rw_regs[0][15];
    assign pl_tcn_temp_ovr_en = rw_regs[0][16];
    assign pl_tcn_fs_shift    = rw_regs[0][20:19];

    // Per-axis live telemetry buses from mems_hil_top[0..2]
    logic [NUM_AXES-1:0]        tick_pulse;
    logic [NUM_AXES-1:0]        ctrl_done;
    logic [NUM_AXES-1:0]        step_done;
    logic [NUM_AXES-1:0]        clq_slew_hold;
    logic signed [15:0]         x_q14       [0:NUM_AXES-1];
    logic signed [15:0]         y_q14       [0:NUM_AXES-1];
    logic signed [23:0]         dx_bus      [0:NUM_AXES-1];
    logic signed [23:0]         dy_bus      [0:NUM_AXES-1];
    logic signed [23:0]         sx_bus      [0:NUM_AXES-1];
    logic signed [23:0]         sy_bus      [0:NUM_AXES-1];
    logic signed [31:0]         pll_adj_bus [0:NUM_AXES-1];
    logic signed [31:0]         agc_adj_bus [0:NUM_AXES-1];
    logic signed [31:0]         clq_adj_bus [0:NUM_AXES-1];
    logic signed [31:0]         ftr_adj_bus [0:NUM_AXES-1];

    logic [31:0] frame_cnt;
    logic        stream_ovf;
    logic        step_done_sticky;

    // Helper: which axes receive a write for the current axis_sel
    logic [NUM_AXES-1:0] wr_axis_mask;
    logic                wr_is_per_axis;
    assign wr_axis_mask[0] = (axis_sel == 2'd0) || (axis_sel == 2'd3);
    assign wr_axis_mask[1] = (axis_sel == 2'd1) || (axis_sel == 2'd3);
    assign wr_axis_mask[2] = (axis_sel == 2'd2) || (axis_sel == 2'd3);
    assign wr_is_per_axis  = (wr_idx == 6'd3) ||
                             ((wr_idx >= 6'd21) && (wr_idx <= 6'd38)) ||
                             (wr_idx == 6'd42) || (wr_idx == 6'd44);

    // Local pipelined AXI-Lite reset & read-axis fanout registers (>300 MHz!)
    (* equivalent_register_removal = "no", max_fanout = 64 *) logic axil_rst_n_r;
    (* equivalent_register_removal = "no" *) logic [1:0] rd_axis_r;

    always_ff @(posedge aclk) begin
        axil_rst_n_r <= aresetn;
        if (!aresetn) begin
            rd_axis_r <= 2'd0;
        end else begin
            rd_axis_r <= rd_axis;
        end
    end

    always_ff @(posedge aclk) begin
        if (!axil_rst_n_r) begin
            state_load_pulse      <= '0;
            pi_load_pulse         <= '0;
            tcn_manual_step_pulse <= 1'b0;
            tcn_rst_pulse         <= 1'b0;
            ax_wr_en_r            <= '0;

            for (int i = 0; i < NUM_RW_REGS; i++) begin
                rw_regs[i] <= 32'h0;
            end
            for (int a = 0; a < NUM_AXES; a++) begin
                ax_wr_idx_r[a]   <= 6'd0;
                ax_wr_data_r[a]  <= 32'h0;
                ax_wr_strb_r[a]  <= 4'h0;
                ax_base_freq[a]  <= 32'd47244640; // 11 kHz @ 1 MHz NCO tuning word
                ax_drive_phi[a]  <= 32'h0;
                for (int j = 0; j < 18; j++) begin
                    ax_plant_lo_hi[a][j] <= 32'h0;
                end
            end
            // Independent uncorrelated default PRNG seeds for X, Y, Z axes
            ax_noise_seed[0] <= 32'hA5A5_1337;
            ax_noise_seed[1] <= 32'hB6B6_2448;
            ax_noise_seed[2] <= 32'hC7C7_3559;

            // Sensible Stage 1 defaults (DRG 11 kHz, Q=100k @ 1 MHz HIL tick)
            rw_regs[0]  <= 32'h0000_001E; // enable PLL/AGC/CLQ/FTR, run=0, triad=0, axis_sel=0
            rw_regs[1]  <= 32'h0008_01F4; // lpf_shift=8 (~622 Hz @ 1MHz), decim=500 (2 kHz)
            rw_regs[2]  <= 32'd256;       // 256 frames per DMA TLAST burst
            rw_regs[4]  <= 32'd4194304;   // DX setpoint = 1.0 in Q2.22
            rw_regs[39] <= 32'd34360;     // half_dt_q36 = 0.5e-6 * 2^36
            rw_regs[41] <= 32'h0000_0000; // 0xA4 NOISE_CFG
            rw_regs[43] <= 32'h0000_0000; // 0xAC RRW_CFG[19:0] + NOTCH_TAP[29:20]
        end else begin
            state_load_pulse      <= '0;
            pi_load_pulse         <= '0;
            tcn_manual_step_pulse <= 1'b0;
            tcn_rst_pulse         <= 1'b0;
            ax_wr_en_r            <= '0;

            // Stage 2: Commit local per-axis register writes from isolated fanout buffers
            for (int a = 0; a < NUM_AXES; a++) begin
                if (ax_wr_en_r[a]) begin
                    for (int b = 0; b < 4; b++) begin
                        if (ax_wr_strb_r[a][b]) begin
                            if (ax_wr_idx_r[a] == 6'd3) begin
                                ax_base_freq[a][b*8 +: 8] <= ax_wr_data_r[a][b*8 +: 8];
                            end else if ((ax_wr_idx_r[a] >= 6'd21) && (ax_wr_idx_r[a] <= 6'd38)) begin
                                ax_plant_lo_hi[a][5'(ax_wr_idx_r[a] - 6'd21)][b*8 +: 8] <= ax_wr_data_r[a][b*8 +: 8];
                            end else if (ax_wr_idx_r[a] == 6'd42) begin
                                ax_noise_seed[a][b*8 +: 8] <= ax_wr_data_r[a][b*8 +: 8];
                            end else if (ax_wr_idx_r[a] == 6'd44) begin
                                ax_drive_phi[a][b*8 +: 8] <= ax_wr_data_r[a][b*8 +: 8];
                            end
                        end
                    end
                end
            end

            if (bus_wr_en) begin
                if (wr_idx < 6'd48) begin
                    // Stage 1: Update shared register bank (skip dead per-axis shadows -> trims 672 FFs!)
                    if (!wr_is_per_axis) begin
                        for (int b = 0; b < 4; b++) begin
                            if (bus_wr_strb[b]) begin
                                rw_regs[wr_idx][b*8 +: 8] <= bus_wr_data[b*8 +: 8];
                            end
                        end
                    end else begin
                        // Latch per-axis write fanout registers (honors CTRL[14:13] = axis_sel, 3 = broadcast)
                        for (int a = 0; a < NUM_AXES; a++) begin
                            if (wr_axis_mask[a]) begin
                                ax_wr_en_r[a]   <= 1'b1;
                                ax_wr_idx_r[a]  <= wr_idx;
                                ax_wr_data_r[a] <= bus_wr_data;
                                ax_wr_strb_r[a] <= bus_wr_strb;
                            end
                        end
                    end

                    // Auto-clear load pulse bits in CTRL (offset 0x00) using new axis_sel if written
                    if (wr_idx == 6'd0 && bus_wr_strb[0]) begin
                        logic [1:0] load_sel;
                        load_sel = bus_wr_strb[1] ? bus_wr_data[14:13] : axis_sel;
                        for (int a = 0; a < NUM_AXES; a++) begin
                            if ((load_sel == 2'(a)) || (load_sel == 2'd3)) begin
                                state_load_pulse[a] <= bus_wr_data[6];
                                pi_load_pulse[a]    <= bus_wr_data[7];
                            end
                        end
                        rw_regs[0][7:6] <= 2'b00;
                    end
                    if (wr_idx == 6'd0 && bus_wr_strb[2]) begin
                        tcn_manual_step_pulse <= bus_wr_data[17];
                        tcn_rst_pulse         <= bus_wr_data[18];
                        rw_regs[0][18:17]     <= 2'b00;
                    end
                end
            end
        end
    end

    // 2-stage pipelined read channel mux (bus_rd_data -> bus_rd_data_r -> u_axil_if/s_axi_rdata)
    logic [5:0] rd_idx;
    assign rd_idx = bus_rd_addr[7:2];

    logic clq_slew_hold_ro;
    assign clq_slew_hold_ro = triad_en ? (|clq_slew_hold) : clq_slew_hold[rd_axis_r];

    always_comb begin
        if (rd_idx == 6'd3) begin
            bus_rd_data = ax_base_freq[rd_axis_r];
        end else if ((rd_idx >= 6'd21) && (rd_idx <= 6'd38)) begin
            bus_rd_data = ax_plant_lo_hi[rd_axis_r][5'(rd_idx - 6'd21)];
        end else if (rd_idx == 6'd42) begin
            bus_rd_data = ax_noise_seed[rd_axis_r];
        end else if (rd_idx == 6'd44) begin
            bus_rd_data = ax_drive_phi[rd_axis_r];
        end else if (rd_idx < 6'd48) begin
            bus_rd_data = rw_regs[rd_idx];
        end else begin
            unique case (rd_idx)
                6'd48: bus_rd_data = {{8{dx_telem[rd_axis_r][23]}}, dx_telem[rd_axis_r]}; // 0xC0 DX_RO
                6'd49: bus_rd_data = {{8{dy_telem[rd_axis_r][23]}}, dy_telem[rd_axis_r]}; // 0xC4 DY_RO
                6'd50: bus_rd_data = {{8{sx_bus[rd_axis_r][23]}}, sx_bus[rd_axis_r]};     // 0xC8 SX_RO
                6'd51: bus_rd_data = {{8{sy_bus[rd_axis_r][23]}}, sy_bus[rd_axis_r]};     // 0xCC SY_RO
                6'd52: bus_rd_data = pll_adj_bus[rd_axis_r];                              // 0xD0 PLL_ADJ_RO
                6'd53: bus_rd_data = agc_adj_bus[rd_axis_r];                              // 0xD4 AGC_ADJ_RO
                6'd54: bus_rd_data = clq_adj_bus[rd_axis_r];                              // 0xD8 CLQ_ADJ_RO
                6'd55: bus_rd_data = ftr_adj_bus[rd_axis_r];                              // 0xDC FTR_ADJ_RO
                6'd56: bus_rd_data = {y_q14[rd_axis_r], x_q14[rd_axis_r]};                // 0xE0 PICKOFF_XY
                6'd57: bus_rd_data = {16'h0001, 8'd3, axis_sel, triad_en,
                                      clq_slew_hold_ro, stream_ovf,
                                      rw_regs[0][0], step_done_sticky, 1'b1};             // 0xE4 STATUS
                6'd58: bus_rd_data = frame_cnt;                                           // 0xE8 FRAME_CNT
                6'd59: bus_rd_data = VERSION_ID;                                          // 0xEC VERSION
                6'd60: bus_rd_data = tcn_bias_mdph;                                       // 0xF0 TCN_BIAS_MDPH (gated by CTRL[15])
                6'd61: bus_rd_data = {tcn_step_cnt, 8'hA5, 4'd3, 1'b0,
                                      tcn_busy, tcn_valid, pl_tcn_en};                    // 0xF4 TCN_STATUS ([15:8]=0xA5, [7:4]=3 Tier-3 II=14 FTRT)
                6'd62: bus_rd_data = {{16{tcn_temp_dT_q8[15]}}, tcn_temp_dT_q8};          // 0xF8 TCN_TEMP_Q8
                6'd63: bus_rd_data = tcn_bias_raw_mdph;                                   // 0xFC TCN_BIAS_RAW_MDPH
                default: bus_rd_data = 32'hDEAD_BEEF;
            endcase
        end
    end

    always_ff @(posedge aclk) begin
        if (!axil_rst_n_r) begin
            bus_rd_data_r <= 32'h0;
        end else begin
            bus_rd_data_r <= bus_rd_data;
        end
    end

    // ------------------------------------------------------------------------
    // 2. Decode Register Fields -> 3x Parallel mems_hil_top Cores (X, Y, Z)
    //    Dedicated registered local reset flops per axis + wrapper + PL TCN
    //    eliminate high-fanout combinational reset paths at 240+ MHz!
    // ------------------------------------------------------------------------
    (* equivalent_register_removal = "no" *) logic [NUM_AXES-1:0] core_rst_n_ax_r;
    (* equivalent_register_removal = "no" *) logic                core_rst_n_wrap_r;
    (* equivalent_register_removal = "no" *) logic                tcn_rst_n_r;
    logic run_en;
    logic stream_rate_en;
    logic notch_2f0_en;

    assign run_en         = rw_regs[0][0];
    assign stream_rate_en = rw_regs[0][8];
    assign notch_2f0_en   = rw_regs[0][10];

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            core_rst_n_ax_r   <= '0;
            core_rst_n_wrap_r <= 1'b0;
            tcn_rst_n_r       <= 1'b0;
        end else begin
            for (int a = 0; a < NUM_AXES; a++) begin
                core_rst_n_ax_r[a] <= !rw_regs[0][5];
            end
            core_rst_n_wrap_r <= !rw_regs[0][5];
            tcn_rst_n_r       <= !rw_regs[0][5] && !tcn_rst_pulse;
        end
    end

    // Per-axis opt-in zero-DSP 4-tap 2*f0 (22 kHz @ 1 MHz) comb notch on DX/DY telemetry:
    //   H(z) = 1/4 * (1 + z^-23) * (1 + z^-22) -> -60.5 dB at 22 kHz, exact 1.0 DC gain.
    //   Reset-free shift registers infer UltraScale+ SRLC32E LUTs (0 DSP, 0 BRAM);
    //   notch_warm gates output until 46 ticks flush the delay line cleanly.
    logic signed [23:0] dx_telem [0:NUM_AXES-1];
    logic signed [23:0] dy_telem [0:NUM_AXES-1];

    logic [15:0] decim_div;
    logic [3:0]  lpf_shift;
    logic [3:0]  boxcar_log2;
    logic [31:0] pkt_frames;

    assign decim_div   = (rw_regs[1][15:0] == 16'd0) ? 16'd1 : rw_regs[1][15:0];
    assign lpf_shift   = rw_regs[1][19:16];
    assign boxcar_log2 = rw_regs[1][23:20]; // 0=point-sample, 1..14=2^K pre-decimation boxcar (0 DSP)
    assign pkt_frames  = (rw_regs[2] == 32'd0) ? 32'd1 : rw_regs[2];

    // Zero-DSP power-of-2 pre-decimation boxcar window over final 2^K ticks before decim_strobe:
    //   Registered config & dynamic SRLC32E 2*f0 notch taps break 250 MHz wrapper setup paths!
    logic [15:0]        boxcar_n;
    logic               boxcar_active_c;
    logic [15:0]        boxcar_win_start_c;
    logic signed [45:0] boxcar_round_c;
    logic [15:0]        decim_div_m1_r;
    logic [31:0]        pkt_frames_m1_r;
    logic [3:0]         boxcar_log2_r;
    logic               boxcar_active_r;
    logic [15:0]        boxcar_win_start_r;
    logic signed [45:0] boxcar_round_r;
    logic [4:0]         notch_d1_r;
    logic [4:0]         notch_d2_r;

    assign boxcar_n           = 16'd1 << boxcar_log2;
    assign boxcar_active_c    = (boxcar_log2 != 4'd0) && (boxcar_log2 <= 4'd14) &&
                                ({1'b0, boxcar_n} <= {1'b0, decim_div});
    assign boxcar_win_start_c = decim_div - boxcar_n;
    assign boxcar_round_c     = boxcar_active_c ? (46'sd1 <<< (boxcar_log2 - 4'd1)) : 46'sd0;

    always_ff @(posedge aclk) begin
        if (!axil_rst_n_r) begin
            decim_div_m1_r     <= 16'd499;
            pkt_frames_m1_r    <= 32'd0;
            boxcar_log2_r      <= 4'd0;
            boxcar_active_r    <= 1'b0;
            boxcar_win_start_r <= 16'd0;
            boxcar_round_r     <= 46'sd0;
            notch_d1_r         <= 5'd22; // Legacy 1 MHz 22 kHz comb notch (z^-23)
            notch_d2_r         <= 5'd21; // Legacy 1 MHz 22 kHz comb notch (z^-22)
        end else begin
            decim_div_m1_r     <= decim_div - 16'd1;
            pkt_frames_m1_r    <= pkt_frames - 32'd1;
            boxcar_log2_r      <= boxcar_log2;
            boxcar_active_r    <= boxcar_active_c;
            boxcar_win_start_r <= boxcar_win_start_c;
            boxcar_round_r     <= boxcar_round_c;
            notch_d1_r         <= (rw_regs[43][24:20] == 5'd0) ? 5'd22 :
                                  (rw_regs[43][24:20] >  5'd22) ? 5'd22 : rw_regs[43][24:20];
            notch_d2_r         <= (rw_regs[43][29:25] == 5'd0) ? 5'd21 :
                                  (rw_regs[43][29:25] >  5'd21) ? 5'd21 : rw_regs[43][29:25];
        end
    end

    // Optional MM2S live rate stimulus (1 word/frame when triad_en=0; 3 words/frame when triad_en=1)
    logic               decim_strobe;
    logic [1:0]         mm2s_rem;
    logic [1:0]         mm2s_ax_idx;
    logic signed [35:0] stream_cor_reg  [0:NUM_AXES-1];
    logic signed [35:0] eff_half_cor_dt [0:NUM_AXES-1];

    assign s_axis_tready = stream_rate_en && ((mm2s_rem != 2'd0) || decim_strobe);

    genvar ax;
    generate
        for (ax = 0; ax < NUM_AXES; ax++) begin : gen_axis
            logic ax_run_en;
            assign ax_run_en = (ax == 0) ? run_en : (run_en && triad_en);

            assign eff_half_cor_dt[ax] = stream_rate_en
                ? stream_cor_reg[ax]
                : signed'({ax_plant_lo_hi[ax][17][3:0], ax_plant_lo_hi[ax][16]});

            // Per-axis local config staging registers (breaks cross-die rw_regs fanout into 3x DSP columns at 280+ MHz)
            (* equivalent_register_removal = "no" *) logic [7:0]         tick_div_ax_r;
            (* equivalent_register_removal = "no" *) logic [3:0]         lpf_shift_ax_r;
            (* equivalent_register_removal = "no" *) logic [5:0]         en_flags_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [23:0] dx_sp_ax_r, sx_sp_ax_r, sy_sp_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [23:0] pll_kp_ax_r, pll_ki_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [23:0] agc_kp_ax_r, agc_ki_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [23:0] clq_kp_ax_r, clq_ki_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [23:0] ftr_kp_ax_r, ftr_ki_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [23:0] phi_freqco_ax_r;
            (* equivalent_register_removal = "no" *) logic [23:0]        slew_thr_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [15:0] decouple_k_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [35:0] half_dt_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [35:0] cos_tx_ax_r, sin_tx_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [35:0] cos_ty_ax_r, sin_ty_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [35:0] hgx_ax_r, hgy_ax_r;
            (* equivalent_register_removal = "no" *) logic signed [35:0] hkxy_ax_r, hgxy_ax_r;
            (* equivalent_register_removal = "no" *) logic [15:0]        force_noise_ax_r, adc_noise_ax_r;
            (* equivalent_register_removal = "no" *) logic [19:0]        rrw_step_ax_r;

            always_ff @(posedge aclk) begin
                if (!axil_rst_n_r) begin
                    tick_div_ax_r    <= 8'd0;
                    lpf_shift_ax_r   <= 4'd8;
                    en_flags_ax_r    <= 6'd0;
                    dx_sp_ax_r       <= 24'sd4194304;
                    sx_sp_ax_r       <= 24'sd0;
                    sy_sp_ax_r       <= 24'sd0;
                    pll_kp_ax_r      <= 24'sd0;
                    pll_ki_ax_r      <= 24'sd0;
                    agc_kp_ax_r      <= 24'sd0;
                    agc_ki_ax_r      <= 24'sd0;
                    clq_kp_ax_r      <= 24'sd0;
                    clq_ki_ax_r      <= 24'sd0;
                    ftr_kp_ax_r      <= 24'sd0;
                    ftr_ki_ax_r      <= 24'sd0;
                    phi_freqco_ax_r  <= 24'sd0;
                    slew_thr_ax_r    <= 24'd0;
                    decouple_k_ax_r  <= 16'sd0;
                    half_dt_ax_r     <= 36'sd0;
                    cos_tx_ax_r      <= 36'sd0;
                    sin_tx_ax_r      <= 36'sd0;
                    cos_ty_ax_r      <= 36'sd0;
                    sin_ty_ax_r      <= 36'sd0;
                    hgx_ax_r         <= 36'sd0;
                    hgy_ax_r         <= 36'sd0;
                    hkxy_ax_r        <= 36'sd0;
                    hgxy_ax_r        <= 36'sd0;
                    force_noise_ax_r <= 16'd0;
                    adc_noise_ax_r   <= 16'd0;
                    rrw_step_ax_r    <= 20'd0;
                end else begin
                    tick_div_ax_r    <= rw_regs[1][31:24];
                    lpf_shift_ax_r   <= lpf_shift;
                    en_flags_ax_r    <= {rw_regs[0][11], rw_regs[0][9], rw_regs[0][4:1]};
                    dx_sp_ax_r       <= signed'(rw_regs[4][23:0]);
                    sx_sp_ax_r       <= signed'(rw_regs[5][23:0]);
                    sy_sp_ax_r       <= signed'(rw_regs[6][23:0]);
                    pll_kp_ax_r      <= signed'(rw_regs[7][23:0]);
                    pll_ki_ax_r      <= signed'(rw_regs[8][23:0]);
                    agc_kp_ax_r      <= signed'(rw_regs[9][23:0]);
                    agc_ki_ax_r      <= signed'(rw_regs[10][23:0]);
                    clq_kp_ax_r      <= signed'(rw_regs[11][23:0]);
                    clq_ki_ax_r      <= signed'(rw_regs[12][23:0]);
                    ftr_kp_ax_r      <= signed'(rw_regs[13][23:0]);
                    ftr_ki_ax_r      <= signed'(rw_regs[14][23:0]);
                    phi_freqco_ax_r  <= signed'(rw_regs[45][23:0]);
                    slew_thr_ax_r    <= rw_regs[46][23:0];
                    decouple_k_ax_r  <= signed'(rw_regs[47][15:0]);
                    half_dt_ax_r     <= signed'({rw_regs[40][3:0], rw_regs[39]});
                    cos_tx_ax_r      <= signed'({ax_plant_lo_hi[ax][1][3:0],  ax_plant_lo_hi[ax][0]});
                    sin_tx_ax_r      <= signed'({ax_plant_lo_hi[ax][3][3:0],  ax_plant_lo_hi[ax][2]});
                    cos_ty_ax_r      <= signed'({ax_plant_lo_hi[ax][5][3:0],  ax_plant_lo_hi[ax][4]});
                    sin_ty_ax_r      <= signed'({ax_plant_lo_hi[ax][7][3:0],  ax_plant_lo_hi[ax][6]});
                    hgx_ax_r         <= signed'({ax_plant_lo_hi[ax][9][3:0],  ax_plant_lo_hi[ax][8]});
                    hgy_ax_r         <= signed'({ax_plant_lo_hi[ax][11][3:0], ax_plant_lo_hi[ax][10]});
                    hkxy_ax_r        <= signed'({ax_plant_lo_hi[ax][13][3:0], ax_plant_lo_hi[ax][12]});
                    hgxy_ax_r        <= signed'({ax_plant_lo_hi[ax][15][3:0], ax_plant_lo_hi[ax][14]});
                    force_noise_ax_r <= rw_regs[41][15:0];
                    adc_noise_ax_r   <= rw_regs[41][31:16];
                    rrw_step_ax_r    <= rw_regs[43][19:0];
                end
            end

            mems_hil_top #(.TICK_DIV(TICK_DIV)) u_hil (
                .clk                (aclk),
                .rst_n              (core_rst_n_ax_r[ax]),
                .run_enable         (ax_run_en),
                .tick_div_cfg       (tick_div_ax_r),

                .state_load         (state_load_pulse[ax]),
                .x_init             (signed'({rw_regs[18][15:0], rw_regs[17]})),
                .vx_init            (signed'({rw_regs[20][15:0], rw_regs[19]})),
                .y_init             (48'sd0),
                .vy_init            (48'sd0),

                .pi_load            (pi_load_pulse[ax]),
                .pll_init           (signed'(rw_regs[15])),
                .agc_init           (signed'(rw_regs[16])),

                .cos_tx             (cos_tx_ax_r),
                .sin_tx             (sin_tx_ax_r),
                .cos_ty             (cos_ty_ax_r),
                .sin_ty             (sin_ty_ax_r),
                .half_gx_dt         (hgx_ax_r),
                .half_gy_dt         (hgy_ax_r),
                .half_kxy_dt        (hkxy_ax_r),
                .half_gxy_dt        (hgxy_ax_r),
                .half_cor_dt        (eff_half_cor_dt[ax]),
                .half_dt_q36        (half_dt_ax_r),
                .force_noise_amp    (force_noise_ax_r),
                .adc_noise_amp      (adc_noise_ax_r),
                .rrw_step_amp       (rrw_step_ax_r),
                .noise_seed         (ax_noise_seed[ax]),

                .base_freq_word     (ax_base_freq[ax]),
                .lpf_shift          (lpf_shift_ax_r),
                .enable_pll         (en_flags_ax_r[0]),
                .enable_agc         (en_flags_ax_r[1]),
                .enable_clq         (en_flags_ax_r[2]),
                .enable_ftr         (en_flags_ax_r[3]),
                .mode_swap          (en_flags_ax_r[4]),
                .clq_slew_freeze_en (en_flags_ax_r[5]),

                .dx_setpoint        (dx_sp_ax_r),
                .sx_setpoint        (sx_sp_ax_r),
                .sy_setpoint        (sy_sp_ax_r),

                .drive_phi_base     (signed'(ax_drive_phi[ax][23:0])),
                .drive_phi_freqco   (phi_freqco_ax_r),
                .slew_sx_thresh     (slew_thr_ax_r),
                .clq_decouple_k     (decouple_k_ax_r),

                .pll_kp             (pll_kp_ax_r),
                .pll_ki             (pll_ki_ax_r),
                .agc_kp             (agc_kp_ax_r),
                .agc_ki             (agc_ki_ax_r),
                .clq_kp             (clq_kp_ax_r),
                .clq_ki             (clq_ki_ax_r),
                .ftr_kp             (ftr_kp_ax_r),
                .ftr_ki             (ftr_ki_ax_r),

                .tick_pulse         (tick_pulse[ax]),
                .ctrl_done          (ctrl_done[ax]),
                .step_done          (step_done[ax]),
                .clq_slew_hold      (clq_slew_hold[ax]),
                .x_q14              (x_q14[ax]),
                .y_q14              (y_q14[ax]),
                .dx_out             (dx_bus[ax]),
                .dy_out             (dy_bus[ax]),
                .sx_out             (sx_bus[ax]),
                .sy_out             (sy_bus[ax]),
                .pll_adj_out        (pll_adj_bus[ax]),
                .agc_adj_out        (agc_adj_bus[ax]),
                .clq_adj_out        (clq_adj_bus[ax]),
                .ftr_adj_out        (ftr_adj_bus[ax])
            );

            // Opt-in zero-DSP dynamic SRLC32E 2*f0 comb notch (1 + z^-(d1+1))(1 + z^-(d2+1))/4
            //   Default (0): d1=22, d2=21 -> 22 kHz @ 1 MHz (-60.5 dB);
            //   500 kHz: d1=11, d2=10; 250 kHz: d1=5, d2=4; 200 kHz: d1=4, d2=3!
            logic signed [23:0] dx_dly [0:22];
            logic signed [23:0] dy_dly [0:22];
            logic signed [24:0] dx_s1_dly [0:21];
            logic signed [24:0] dy_s1_dly [0:21];
            logic signed [24:0] dx_s1_now, dy_s1_now;
            logic signed [25:0] dx_s2_now, dy_s2_now;
            logic signed [23:0] dx_notch_r, dy_notch_r;
            logic [5:0]         notch_warm_cnt;
            logic               notch_warm;

            assign dx_s1_now  = 25'(dx_bus[ax]) + 25'(dx_dly[notch_d1_r]);
            assign dy_s1_now  = 25'(dy_bus[ax]) + 25'(dy_dly[notch_d1_r]);
            assign dx_s2_now  = 26'(dx_s1_now) + 26'(dx_s1_dly[notch_d2_r]) + 26'sd2;
            assign dy_s2_now  = 26'(dy_s1_now) + 26'(dy_s1_dly[notch_d2_r]) + 26'sd2;
            assign notch_warm = (notch_warm_cnt == 6'd46);

            // Reset-free shift lines for SRLC32E dynamic-tap inference (clocked on coherent ctrl_done)
            always_ff @(posedge aclk) begin
                if (ctrl_done[ax]) begin
                    dx_dly[0]    <= dx_bus[ax];
                    dy_dly[0]    <= dy_bus[ax];
                    dx_s1_dly[0] <= dx_s1_now;
                    dy_s1_dly[0] <= dy_s1_now;
                    for (int k = 1; k < 23; k++) begin
                        dx_dly[k] <= dx_dly[k - 1];
                        dy_dly[k] <= dy_dly[k - 1];
                    end
                    for (int k = 1; k < 22; k++) begin
                        dx_s1_dly[k] <= dx_s1_dly[k - 1];
                        dy_s1_dly[k] <= dy_s1_dly[k - 1];
                    end
                    dx_notch_r <= dx_s2_now[25:2];
                    dy_notch_r <= dy_s2_now[25:2];
                end
            end

            always_ff @(posedge aclk) begin
                if (!core_rst_n_ax_r[ax]) begin
                    notch_warm_cnt <= 6'd0;
                end else if (ctrl_done[ax] && !notch_warm) begin
                    notch_warm_cnt <= notch_warm_cnt + 6'd1;
                end
            end

            assign dx_telem[ax] = (notch_2f0_en && notch_warm) ? dx_notch_r : dx_bus[ax];
            assign dy_telem[ax] = (notch_2f0_en && notch_warm) ? dy_notch_r : dy_bus[ax];

            logic notch_unused_ok;
            assign notch_unused_ok = &{1'b0, dx_s2_now[1:0], dy_s2_now[1:0]};
        end
    endgenerate

    // ------------------------------------------------------------------------
    // 3. Decimated 8-Word (Single-Axis) or 24-Word (3-Axis Triad) Packetizer
    //    with Opt-In Zero-DSP Power-of-2 Pre-Decimation Boxcar (REG_DECIM[23:20])
    //    Uses ONE time-shared 46-bit barrel shifter across 8/24 clocks after
    //    decim_strobe (saving ~4,100 LUTs vs 24 parallel shifters -> 200 MHz!).
    // ------------------------------------------------------------------------
    logic [15:0]        decim_cnt;
    logic [31:0]        snap_words [0:23];
    logic [4:0]         word_idx;
    logic [4:0]         frame_last_word;
    logic               tx_active;
    logic [31:0]        burst_frame_cnt;
    logic [31:0]        m_axis_tdata_r;
    logic               m_axis_tvalid_r;
    logic               m_axis_tlast_r;
    logic               tx_ready_int;
    assign tx_ready_int = !m_axis_tvalid_r || m_axis_tready;
    logic signed [31:0] telem_in   [0:NUM_AXES-1][0:7];
    logic signed [45:0] box_acc    [0:NUM_AXES-1][0:7];
    logic signed [45:0] box_sum    [0:NUM_AXES-1][0:7];

    // Time-shared 2-stage pipelined barrel shifter draining box_acc -> snap_words (1 word/clk, >250 MHz!)
    logic               box_drain_active;
    logic [4:0]         box_drain_idx;
    logic               drain_valid_d1;
    logic [4:0]         drain_idx_d1;
    logic signed [45:0] drain_sum_r;
    logic [1:0]         drain_ax;
    logic [2:0]         drain_ch;
    logic signed [45:0] drain_val_sel;
    logic signed [45:0] drain_shifted;

    assign drain_ax      = box_drain_idx[4:3];
    assign drain_ch      = box_drain_idx[2:0];
    assign drain_val_sel = (drain_ax < 2'd3) ? box_acc[drain_ax][drain_ch] : 46'sd0;
    assign drain_shifted = drain_sum_r >>> boxcar_log2_r;

    always_comb begin
        for (int a = 0; a < NUM_AXES; a++) begin
            telem_in[a][0] = {{8{dx_telem[a][23]}}, dx_telem[a]};
            telem_in[a][1] = {{8{dy_telem[a][23]}}, dy_telem[a]};
            telem_in[a][2] = {{8{sx_bus[a][23]}},   sx_bus[a]};
            telem_in[a][3] = {{8{sy_bus[a][23]}},   sy_bus[a]};
            telem_in[a][4] = pll_adj_bus[a];
            telem_in[a][5] = agc_adj_bus[a];
            telem_in[a][6] = clq_adj_bus[a];
            telem_in[a][7] = ftr_adj_bus[a];
            for (int ch = 0; ch < 8; ch++) begin
                if (decim_cnt == boxcar_win_start_r) begin
                    box_sum[a][ch] = 46'(telem_in[a][ch]);
                end else begin
                    box_sum[a][ch] = box_acc[a][ch] + 46'(telem_in[a][ch]);
                end
            end
        end
    end

    assign decim_strobe    = ctrl_done[0] && (decim_cnt == decim_div_m1_r);
    assign frame_last_word = triad_en ? 5'd23 : 5'd7;

    always_ff @(posedge aclk) begin
        if (!core_rst_n_wrap_r) begin
            decim_cnt        <= 16'd0;
            tx_active        <= 1'b0;
            box_drain_active <= 1'b0;
            box_drain_idx    <= 5'd0;
            drain_valid_d1   <= 1'b0;
            drain_idx_d1     <= 5'd0;
            drain_sum_r      <= 46'sd0;
            word_idx         <= 5'd0;
            burst_frame_cnt  <= 32'd0;
            m_axis_tdata_r   <= 32'd0;
            m_axis_tvalid_r  <= 1'b0;
            m_axis_tlast_r   <= 1'b0;
            frame_cnt        <= 32'd0;
            stream_ovf       <= 1'b0;
            step_done_sticky <= 1'b0;
            mm2s_rem         <= 2'd0;
            mm2s_ax_idx      <= 2'd0;
            for (int a = 0; a < NUM_AXES; a++) begin
                stream_cor_reg[a] <= 36'sd0;
                for (int ch = 0; ch < 8; ch++) begin
                    box_acc[a][ch] <= 46'sd0;
                end
            end
            for (int i = 0; i < 24; i++) begin
                snap_words[i] <= 32'd0;
            end
        end else begin
            if (step_done[0]) begin
                step_done_sticky <= 1'b1;
            end

            if (ctrl_done[0]) begin
                if (decim_cnt == decim_div_m1_r) begin
                    decim_cnt <= 16'd0;
                end else begin
                    decim_cnt <= decim_cnt + 16'd1;
                end

                // Pre-decimation boxcar accumulator update (0 DSPs; no idle fanout clear needed)
                if (boxcar_active_r && (decim_cnt >= boxcar_win_start_r)) begin
                    for (int a = 0; a < NUM_AXES; a++) begin
                        for (int ch = 0; ch < 8; ch++) begin
                            box_acc[a][ch] <= box_sum[a][ch];
                        end
                    end
                end
            end

            // MM2S live rate stimulus ingest (1 word in single-axis, 3 words in triad mode)
            if (stream_rate_en) begin
                if (decim_strobe) begin
                    if (s_axis_tvalid) begin
                        stream_cor_reg[0] <= signed'({{4{s_axis_tdata[31]}}, s_axis_tdata});
                        if (triad_en) begin
                            mm2s_rem    <= 2'd2;
                            mm2s_ax_idx <= 2'd1;
                        end else begin
                            mm2s_rem    <= 2'd0;
                            mm2s_ax_idx <= 2'd0;
                        end
                    end else begin
                        mm2s_rem    <= triad_en ? 2'd3 : 2'd1;
                        mm2s_ax_idx <= 2'd0;
                    end
                end else if ((mm2s_rem != 2'd0) && s_axis_tvalid) begin
                    stream_cor_reg[mm2s_ax_idx] <= signed'({{4{s_axis_tdata[31]}}, s_axis_tdata});
                    mm2s_rem                    <= mm2s_rem - 2'd1;
                    mm2s_ax_idx                 <= mm2s_ax_idx + 2'd1;
                end
            end else begin
                mm2s_rem    <= 2'd0;
                mm2s_ax_idx <= 2'd0;
            end

            // Stage B of boxcar drain pipeline: shift registered sum -> snap_words & launch AXI-Stream
            drain_valid_d1 <= 1'b0;
            if (drain_valid_d1) begin
                snap_words[drain_idx_d1] <= drain_shifted[31:0];
                if (drain_idx_d1 == frame_last_word) begin
                    tx_active <= 1'b1;
                    word_idx  <= 5'd0;
                    frame_cnt <= frame_cnt + 32'd1;
                end
            end

            // Launch 8-word (single-axis) or 24-word (3-axis) telemetry frame
            if (decim_strobe) begin
                if (tx_active || box_drain_active || drain_valid_d1) begin
                    stream_ovf <= 1'b1;
                end else if (boxcar_active_r) begin
                    // Drain 8 or 24 words through the 2-stage pipelined barrel shifter
                    box_drain_active <= 1'b1;
                    box_drain_idx    <= 5'd0;
                end else begin
                    for (int a = 0; a < NUM_AXES; a++) begin
                        for (int ch = 0; ch < 8; ch++) begin
                            snap_words[a*8 + ch] <= telem_in[a][ch];
                        end
                    end
                    tx_active <= 1'b1;
                    word_idx  <= 5'd0;
                    frame_cnt <= frame_cnt + 32'd1;
                end
            end else if (box_drain_active) begin
                // Stage A: register rounding sum & clear drained accumulator slot
                drain_sum_r    <= drain_val_sel + boxcar_round_r;
                drain_idx_d1   <= box_drain_idx;
                drain_valid_d1 <= 1'b1;
                if (drain_ax < 2'd3) begin
                    box_acc[drain_ax][drain_ch] <= 46'sd0;
                end
                if (box_drain_idx == frame_last_word) begin
                    box_drain_active <= 1'b0;
                    box_drain_idx    <= 5'd0;
                end else begin
                    box_drain_idx <= box_drain_idx + 5'd1;
                end
            end

            // Independent of decim_strobe (breaks decim_cnt -> burst_frame_cnt/R setup path at 280+ MHz!)
            if (tx_active && tx_ready_int) begin
                if (word_idx == frame_last_word) begin
                    tx_active <= 1'b0;
                    word_idx  <= 5'd0;
                    if (burst_frame_cnt == pkt_frames_m1_r) begin
                        burst_frame_cnt <= 32'd0;
                    end else begin
                        burst_frame_cnt <= burst_frame_cnt + 32'd1;
                    end
                end else begin
                    word_idx <= word_idx + 5'd1;
                end
            end

            // 1-stage AXI4-Stream forward register slice (eliminates combinational TLAST path into axi_dma_0 at 280+ MHz)
            if (tx_ready_int) begin
                if (tx_active) begin
                    m_axis_tvalid_r <= 1'b1;
                    m_axis_tdata_r  <= snap_words[word_idx];
                    m_axis_tlast_r  <= (word_idx == frame_last_word) && (burst_frame_cnt == pkt_frames_m1_r);
                end else begin
                    m_axis_tvalid_r <= 1'b0;
                    m_axis_tlast_r  <= 1'b0;
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // 4. On-Chip INT8 Dilated Causal TCN Thermal-Hysteresis Compensator
    //    Runs autonomously in PL fabric on every decimated frame (or manual AXI
    //    strobe CTRL[17]) from live PLL self-thermometry delta-f (pll_adj_bus[0]).
    // ------------------------------------------------------------------------
    mems_tcn_hyst_int8 u_pl_tcn (
        .clk              (aclk),
        .rst_n            (tcn_rst_n_r),
        .tcn_en           (pl_tcn_en),
        .step_valid       (decim_strobe || tcn_manual_step_pulse),
        .pll_adj_in       (pll_adj_bus[0]),
        .fs_shift         (pl_tcn_fs_shift),
        .temp_override_en (pl_tcn_temp_ovr_en),
        .temp_override_q8 (signed'(rw_regs[47][31:16])),
        .bias_mdph_out    (tcn_bias_mdph),
        .bias_mdph_raw    (tcn_bias_raw_mdph),
        .temp_dT_q8_out   (tcn_temp_dT_q8),
        .tcn_busy         (tcn_busy),
        .tcn_valid        (tcn_valid),
        .tcn_step_cnt     (tcn_step_cnt)
    );

    assign m_axis_tdata  = m_axis_tdata_r;
    assign m_axis_tvalid = m_axis_tvalid_r;
    assign m_axis_tlast  = m_axis_tlast_r;

    logic unused_ok;
    assign unused_ok = &{1'b0, drain_shifted[45:32], bus_rd_en, bus_wr_addr[1:0], bus_rd_addr[1:0], s_axis_tlast,
                         tick_pulse, ctrl_done[2:1], step_done[2:1],
                         rw_regs[0][31:21],
                         rw_regs[3],
                         rw_regs[4][31:24], rw_regs[5][31:24], rw_regs[6][31:24],
                         rw_regs[7][31:24], rw_regs[8][31:24], rw_regs[9][31:24],
                         rw_regs[10][31:24], rw_regs[11][31:24], rw_regs[12][31:24],
                         rw_regs[13][31:24], rw_regs[14][31:24],
                         rw_regs[18][31:16], rw_regs[20][31:16],
                         rw_regs[21], rw_regs[22], rw_regs[23], rw_regs[24],
                         rw_regs[25], rw_regs[26], rw_regs[27], rw_regs[28],
                         rw_regs[29], rw_regs[30], rw_regs[31], rw_regs[32],
                         rw_regs[33], rw_regs[34], rw_regs[35], rw_regs[36],
                         rw_regs[37], rw_regs[38], rw_regs[40][31:4],
                         rw_regs[42], rw_regs[43][31:30], rw_regs[44],
                         rw_regs[45][31:24], rw_regs[46][31:24],
                         ax_drive_phi[0][31:24], ax_drive_phi[1][31:24], ax_drive_phi[2][31:24],
                         ax_plant_lo_hi[0][1][31:4],  ax_plant_lo_hi[0][3][31:4],
                         ax_plant_lo_hi[0][5][31:4],  ax_plant_lo_hi[0][7][31:4],
                         ax_plant_lo_hi[0][9][31:4],  ax_plant_lo_hi[0][11][31:4],
                         ax_plant_lo_hi[0][13][31:4], ax_plant_lo_hi[0][15][31:4],
                         ax_plant_lo_hi[0][17][31:4],
                         ax_plant_lo_hi[1][1][31:4],  ax_plant_lo_hi[1][3][31:4],
                         ax_plant_lo_hi[1][5][31:4],  ax_plant_lo_hi[1][7][31:4],
                         ax_plant_lo_hi[1][9][31:4],  ax_plant_lo_hi[1][11][31:4],
                         ax_plant_lo_hi[1][13][31:4], ax_plant_lo_hi[1][15][31:4],
                         ax_plant_lo_hi[1][17][31:4],
                         ax_plant_lo_hi[2][1][31:4],  ax_plant_lo_hi[2][3][31:4],
                         ax_plant_lo_hi[2][5][31:4],  ax_plant_lo_hi[2][7][31:4],
                         ax_plant_lo_hi[2][9][31:4],  ax_plant_lo_hi[2][11][31:4],
                         ax_plant_lo_hi[2][13][31:4], ax_plant_lo_hi[2][15][31:4],
                         ax_plant_lo_hi[2][17][31:4]};

endmodule
