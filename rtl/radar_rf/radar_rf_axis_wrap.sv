// ============================================================================
// Module: radar_rf_axis_wrap
// Description:
//   ZUBoard 1CG Stage 2 Pulse-Doppler Radar AXI4-Lite + AXI4-Stream DSP Slot
//   Wrapper (drop-in replacement for stage0_dsp_slot / mems_hil_axis_wrap).
//
//   Architecture:
//     - Internal multi-target Q1.15 baseband radar echo synthesizer
//       (sv_radar_echo_gen: 4 moving targets + 4-lane CLT AWGN + zero-Doppler
//       clutter, atomic CPI-boundary shadow latching).
//     - 2:1 AXI4-Stream input mux (`CTRL[0] src_sel`):
//         0 = internal sv_radar_echo_gen
//         1 = external s_axis (AXI-DMA MM2S baseband Q1.15 I/Q)
//     - Streaming II = 1 Radar DSP core (sv_radar_rdm_cfar_top):
//         Range FFT -> Ping-Pong BRAM Corner-Turn -> Doppler FFT -> Mag^2 ->
//         BRAM Line-Buffered O(1) 2D CA-CFAR + 3x3 NMS.
//     - Dual independent readout planes (zero PS-PL DMA contention):
//         1) AXI4-Stream Master `m_axis` -> AXI-DMA S2MM (`tkeep = 4'hF`):
//            - `dma_out_mode == 0`: Full RDM uint32 power frame
//              (`N_RANGE * M_PULSES` words, column-major r=0..N-1, d=0..M-1,
//              `tlast` on final bin), buffered by a 2048-deep SDP BRAM FWFT FIFO.
//            - `dma_out_mode == 1`: Sparse CFAR detection packet stream
//              (2x 32-bit words per detection:
//                word0 = {cpi_id[7:0], doppler_bin[11:0], range_bin[11:0]}
//                word1 = det_cut_power[31:0]
//              with `tlast` on word1 of the final detection, or 2-word sentinel
//              `[32'hFFFF_FFFF, 32'h0000_0000]` if 0 detections in the CPI).
//         2) 64-entry AXI4-Lite CFAR Detection FIFO Mailbox (always populated
//            regardless of `dma_out_mode`, enabling Cortex-R5F deterministic
//            polling while Cortex-A53 streams full RDM frames over GbE):
//            - Non-destructive head peek at 0x90/0x94/0x98 + explicit W1P pop
//              at 0x9C (`DET_FIFO_POP`).
//
//   AXI4-Lite Register Map (ADDR_W = 8, byte offsets 0x00 .. 0xFC, @ 0x8001_0000):
//     0x00 (RW/W1P) CTRL           [0] src_sel (0=echo_gen, 1=s_axis MM2S)
//                                  [1] echo_continuous
//                                  [2] echo_start_cpi (W1P, reads 0)
//                                  [3] dma_out_mode (0=full RDM, 1=sparse CFAR)
//                                  [4] soft_reset (W1P, resets datapath/FIFOs)
//                                  [5] det_fifo_clear (W1P, clears mailbox)
//                                  [6] win_range_en (Range FFT Hann window)
//                                  [7] win_doppler_en (Doppler FFT Hann window)
//                                  [8] mti_en (Pre-FFT 3-pulse binomial MTI canceller)
//     0x04 (RW)     CFAR_CFG       [15:0] alpha_q8 (default 16'h0C00 = 12.0)
//                                  [16]   nms_disable (0=3x3 NMS enabled, 1=off)
//                                  [18:17] cfar_mode (0=CA, 1=GO, 2=SO, 3=OS-MED)
//     0x08 (RW)     CFAR_MIN_POW   [31:0] min_power floor (default 32'h0000_0100)
//     0x0C (RW)     ECHO_NOISE_CFG [15:0] noise_amp, [19:16] noise_shift
//     0x10 (RW)     ECHO_CLUT_TGT  [15:0] clutter_amp, [19:16] tgt_enable[3:0]
//     0x14 (RW)     TGT0_PHASE_R   [31:0] Target 0 fast-time phase inc
//     0x18 (RW)     TGT0_PHASE_D   [31:0] Target 0 slow-time phase inc
//     0x1C (RW)     TGT0_AMP       [15:0] Target 0 Q1.15 amplitude
//     0x20 (RW)     TGT1_PHASE_R   [31:0] Target 1 fast-time phase inc
//     0x24 (RW)     TGT1_PHASE_D   [31:0] Target 1 slow-time phase inc
//     0x28 (RW)     TGT1_AMP       [15:0] Target 1 Q1.15 amplitude
//     0x2C (RW)     TGT2_PHASE_R   [31:0] Target 2 fast-time phase inc
//     0x30 (RW)     TGT2_PHASE_D   [31:0] Target 2 slow-time phase inc
//     0x34 (RW)     TGT2_AMP       [15:0] Target 2 Q1.15 amplitude
//     0x38 (RW)     TGT3_PHASE_R   [31:0] Target 3 fast-time phase inc
//     0x3C (RW)     TGT3_PHASE_D   [31:0] Target 3 slow-time phase inc
//     0x40 (RW)     TGT3_AMP       [15:0] Target 3 Q1.15 amplitude
//     0x44 (RW)     ECHO_SEED      [31:0] PRNG seed (default 0xACE1_BEEF; write reseeds)
//     0x80 (RO)     STATUS         [0] echo_busy, [1] rdm_busy,
//                                  [2] det_fifo_empty, [3] det_fifo_full,
//                                  [4] det_fifo_overflow, [5] axis_tx_overflow,
//                                  [15:8] det_fifo_count, [31:16] last_cpi_det_count
//     0x84 (RO)     CPI_COUNT      [31:0] Completed CPI count (sv_radar_rdm_cfar_top)
//     0x88 (RO)     ECHO_CPI_COUNT [31:0] Generated CPI count (sv_radar_echo_gen)
//     0x8C (RO)     GRID_INFO      {N_RANGE[15:0], M_PULSES[15:0]}
//     0x90 (RO)     DET_FIFO_META  Peek head: {cpi_id[7:0], doppler_bin[11:0], range_bin[11:0]}
//     0x94 (RO)     DET_FIFO_POW   Peek head: det_cut_power[31:0]
//     0x98 (RO)     DET_FIFO_NOISE Peek head: det_noise_est[31:0]
//     0x9C (W1P)    DET_FIFO_POP   Write bit[0]=1 to pop 1 entry from detection FIFO
//     0xE8 (RW)     SCRATCH        [31:0] R/W scratchpad register
//     0xEC (RO)     VERSION        32'h5A55_0201 (Stage 2 Radar Rev 1)
// ============================================================================
`timescale 1ns / 1ps

module radar_rf_axis_wrap #(
    parameter int N_RANGE         = 256,
    parameter int M_PULSES        = 64,
    parameter int N_TARGETS       = 4,
    parameter int DATA_W          = 16,
    parameter int GUARD_W         = 2,
    parameter int G_R             = 1,
    parameter int G_D             = 1,
    parameter int T_R             = 3,
    parameter int T_D             = 2,
    parameter int MAX_DSP_TARGETS = 2,
    parameter int RDM_FIFO_DEPTH  = 2048,
    parameter int DET_FIFO_DEPTH  = 64
) (
    input  logic        aclk,
    input  logic        aresetn,

    // AXI4-Lite Slave (256-byte address space, mapped at 0x8001_0000)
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

    // AXI4-Stream Slave (from AXI-DMA MM2S: {Q[15:0], I[15:0]})
    input  logic [31:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,

    // AXI4-Stream Master (to AXI-DMA S2MM: RDM uint32 power or sparse CFAR stream)
    output logic [31:0] m_axis_tdata,
    output logic [3:0]  m_axis_tkeep,
    output logic        m_axis_tvalid,
    input  logic        m_axis_tready,
    output logic        m_axis_tlast
);

    localparam logic [31:0] VERSION_ID    = 32'h5A55_0201;
    localparam logic [31:0] DEFAULT_SEED  = 32'hACE1_BEEF;
    localparam int          R_W           = $clog2(N_RANGE);
    localparam int          D_W           = $clog2(M_PULSES);
    localparam int          RDM_FIFO_AW   = $clog2(RDM_FIFO_DEPTH);
    localparam int          DET_FIFO_AW   = $clog2(DET_FIFO_DEPTH);
    localparam int          SP_FIFO_DEPTH = 64;
    localparam int          SP_FIFO_AW    = $clog2(SP_FIFO_DEPTH);

    initial begin
        if (N_TARGETS != 4) begin
            $fatal(1, "radar_rf_axis_wrap: N_TARGETS (%0d) must be 4 to match register map", N_TARGETS);
        end
        if ((RDM_FIFO_DEPTH & (RDM_FIFO_DEPTH - 1)) != 0 || RDM_FIFO_DEPTH < 16) begin
            $fatal(1, "radar_rf_axis_wrap: RDM_FIFO_DEPTH (%0d) must be power of 2 >= 16", RDM_FIFO_DEPTH);
        end
        if ((DET_FIFO_DEPTH & (DET_FIFO_DEPTH - 1)) != 0 || DET_FIFO_DEPTH < 8 || DET_FIFO_DEPTH > 128) begin
            $fatal(1, "radar_rf_axis_wrap: DET_FIFO_DEPTH (%0d) must be power of 2 in [8..128]", DET_FIFO_DEPTH);
        end
    end

    // ------------------------------------------------------------------------
    // 1. AXI4-Lite Register Storage & Independent AW/W Handshake
    // ------------------------------------------------------------------------
    logic [31:0] reg_ctrl;
    logic [31:0] reg_cfar_cfg;
    logic [31:0] reg_cfar_min_pow;
    logic [31:0] reg_echo_noise;
    logic [31:0] reg_echo_clut;
    logic [31:0] reg_tgt_phase_r [0:3];
    logic [31:0] reg_tgt_phase_d [0:3];
    logic [31:0] reg_tgt_amp     [0:3];
    logic [31:0] reg_echo_seed;
    logic [31:0] reg_scratch;

    // Auto-clearing 1-cycle W1P control pulses
    logic echo_start_pulse;
    logic soft_rst_pulse;
    logic soft_rst_d1;
    logic det_clear_pulse;
    logic seed_wr_pulse;
    logic det_pop_pulse;

    logic        aw_latched, w_latched;
    logic [7:0]  aw_addr_reg;
    logic [31:0] w_data_reg;
    logic [3:0]  w_strb_reg;

    assign s_axi_awready = !aw_latched && !s_axi_bvalid;
    assign s_axi_wready  = !w_latched  && !s_axi_bvalid;
    assign s_axi_bresp   = 2'b00; // OKAY

    logic wr_fire;
    assign wr_fire = (aw_latched || (s_axi_awvalid && s_axi_awready)) &&
                     (w_latched  || (s_axi_wvalid  && s_axi_wready));

    logic [7:0]  wr_addr_eff;
    logic [31:0] wr_data_eff;
    logic [3:0]  wr_strb_eff;
    logic [5:0]  wr_idx;

    assign wr_addr_eff = aw_latched ? aw_addr_reg : s_axi_awaddr;
    assign wr_data_eff = w_latched  ? w_data_reg  : s_axi_wdata;
    assign wr_strb_eff = w_latched  ? w_strb_reg  : s_axi_wstrb;
    assign wr_idx      = wr_addr_eff[7:2];

    function automatic logic [31:0] apply_wstrb(
        input logic [31:0] old_v,
        input logic [31:0] new_v,
        input logic [3:0]  strb
    );
        logic [31:0] res;
        res = old_v;
        for (int b = 0; b < 4; b++) begin
            if (strb[b]) begin
                res[b*8 +: 8] = new_v[b*8 +: 8];
            end
        end
        return res;
    endfunction

    // Immediate combinational pop strobe on AXI-Lite write to 0x9C so the very
    // next AXI-Lite read immediately observes the advanced FIFO head.
    assign det_pop_pulse = wr_fire && (wr_idx == 6'd39) && wr_strb_eff[0] && wr_data_eff[0];

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            aw_latched       <= 1'b0;
            w_latched        <= 1'b0;
            aw_addr_reg      <= '0;
            w_data_reg       <= '0;
            w_strb_reg       <= '0;
            s_axi_bvalid     <= 1'b0;

            reg_ctrl         <= 32'h0000_0000;
            reg_cfar_cfg     <= 32'h0000_0C00; // alpha_q8 = 12.0 (Q8.8), nms_disable = 0 (NMS on)
            reg_cfar_min_pow <= 32'h0000_0100; // default min_power floor = 256
            reg_echo_noise   <= 32'h0000_0000;
            reg_echo_clut    <= 32'h0000_0000;
            for (int t = 0; t < 4; t++) begin
                reg_tgt_phase_r[t] <= 32'h0000_0000;
                reg_tgt_phase_d[t] <= 32'h0000_0000;
                reg_tgt_amp[t]     <= 32'h0000_0000;
            end
            reg_echo_seed    <= DEFAULT_SEED;
            reg_scratch      <= 32'h0000_0000;

            echo_start_pulse <= 1'b0;
            soft_rst_pulse   <= 1'b0;
            soft_rst_d1      <= 1'b0;
            det_clear_pulse  <= 1'b0;
            seed_wr_pulse    <= 1'b0;
        end else begin
            // Default deassert 1-cycle W1P pulses
            echo_start_pulse <= 1'b0;
            soft_rst_pulse   <= 1'b0;
            soft_rst_d1      <= soft_rst_pulse;
            det_clear_pulse  <= 1'b0;
            seed_wr_pulse    <= 1'b0;

            if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
            end

            if (wr_fire) begin
                aw_latched   <= 1'b0;
                w_latched    <= 1'b0;
                s_axi_bvalid <= 1'b1;

                case (wr_idx)
                    6'd0: begin
                        // CTRL (0x00): W1P bits [2], [4], [5] self-clear in reg_ctrl
                        logic [31:0] nxt_ctrl;
                        nxt_ctrl = apply_wstrb(reg_ctrl, wr_data_eff, wr_strb_eff);
                        if (wr_strb_eff[0]) begin
                            echo_start_pulse <= wr_data_eff[2];
                            soft_rst_pulse   <= wr_data_eff[4];
                            det_clear_pulse  <= wr_data_eff[5];
                        end
                        nxt_ctrl[2]  = 1'b0;
                        nxt_ctrl[4]  = 1'b0;
                        nxt_ctrl[5]  = 1'b0;
                        reg_ctrl    <= nxt_ctrl;
                    end
                    6'd1:  reg_cfar_cfg       <= apply_wstrb(reg_cfar_cfg,       wr_data_eff, wr_strb_eff);
                    6'd2:  reg_cfar_min_pow   <= apply_wstrb(reg_cfar_min_pow,   wr_data_eff, wr_strb_eff);
                    6'd3:  reg_echo_noise     <= apply_wstrb(reg_echo_noise,     wr_data_eff, wr_strb_eff);
                    6'd4:  reg_echo_clut      <= apply_wstrb(reg_echo_clut,      wr_data_eff, wr_strb_eff);
                    6'd5:  reg_tgt_phase_r[0] <= apply_wstrb(reg_tgt_phase_r[0], wr_data_eff, wr_strb_eff);
                    6'd6:  reg_tgt_phase_d[0] <= apply_wstrb(reg_tgt_phase_d[0], wr_data_eff, wr_strb_eff);
                    6'd7:  reg_tgt_amp[0]     <= apply_wstrb(reg_tgt_amp[0],     wr_data_eff, wr_strb_eff);
                    6'd8:  reg_tgt_phase_r[1] <= apply_wstrb(reg_tgt_phase_r[1], wr_data_eff, wr_strb_eff);
                    6'd9:  reg_tgt_phase_d[1] <= apply_wstrb(reg_tgt_phase_d[1], wr_data_eff, wr_strb_eff);
                    6'd10: reg_tgt_amp[1]     <= apply_wstrb(reg_tgt_amp[1],     wr_data_eff, wr_strb_eff);
                    6'd11: reg_tgt_phase_r[2] <= apply_wstrb(reg_tgt_phase_r[2], wr_data_eff, wr_strb_eff);
                    6'd12: reg_tgt_phase_d[2] <= apply_wstrb(reg_tgt_phase_d[2], wr_data_eff, wr_strb_eff);
                    6'd13: reg_tgt_amp[2]     <= apply_wstrb(reg_tgt_amp[2],     wr_data_eff, wr_strb_eff);
                    6'd14: reg_tgt_phase_r[3] <= apply_wstrb(reg_tgt_phase_r[3], wr_data_eff, wr_strb_eff);
                    6'd15: reg_tgt_phase_d[3] <= apply_wstrb(reg_tgt_phase_d[3], wr_data_eff, wr_strb_eff);
                    6'd16: reg_tgt_amp[3]     <= apply_wstrb(reg_tgt_amp[3],     wr_data_eff, wr_strb_eff);
                    6'd17: begin
                        reg_echo_seed <= apply_wstrb(reg_echo_seed, wr_data_eff, wr_strb_eff);
                        seed_wr_pulse <= 1'b1;
                    end
                    6'd58: reg_scratch        <= apply_wstrb(reg_scratch,        wr_data_eff, wr_strb_eff);
                    default: begin
                        // RO or W1P-only addresses (0x9C handled combinatorially above)
                    end
                endcase
            end else begin
                if (s_axi_awvalid && s_axi_awready) begin
                    aw_latched  <= 1'b1;
                    aw_addr_reg <= s_axi_awaddr;
                end
                if (s_axi_wvalid && s_axi_wready) begin
                    w_latched  <= 1'b1;
                    w_data_reg <= s_axi_wdata;
                    w_strb_reg <= s_axi_wstrb;
                end
            end
        end
    end

    // Decoded persistent control signals
    logic reg_src_sel;
    logic reg_echo_cont;
    logic reg_dma_out_mode;
    logic reg_win_range_en;
    logic reg_win_doppler_en;
    logic reg_mti_en;
    logic reg_cfar_nms_en;
    logic core_rst_n;

    assign reg_src_sel        = reg_ctrl[0];
    assign reg_echo_cont      = reg_ctrl[1];
    assign reg_dma_out_mode   = reg_ctrl[3];
    assign reg_win_range_en   = reg_ctrl[6];
    assign reg_win_doppler_en = reg_ctrl[7];
    assign reg_mti_en         = reg_ctrl[8];
    assign reg_cfar_nms_en    = !reg_cfar_cfg[16];
    assign core_rst_n         = aresetn && !soft_rst_pulse;

    // ------------------------------------------------------------------------
    // 2. Internal Baseband Radar Echo Synthesizer (sv_radar_echo_gen)
    // ------------------------------------------------------------------------
    logic [N_TARGETS-1:0][31:0] tgt_phase_r_vec;
    logic [N_TARGETS-1:0][31:0] tgt_phase_d_vec;
    logic [N_TARGETS-1:0][15:0] tgt_amp_vec;

    always_comb begin
        for (int t = 0; t < N_TARGETS; t++) begin
            tgt_phase_r_vec[t] = reg_tgt_phase_r[t];
            tgt_phase_d_vec[t] = reg_tgt_phase_d[t];
            tgt_amp_vec[t]     = reg_tgt_amp[t][15:0];
        end
    end

    logic [31:0] echo_m_tdata;
    logic        echo_m_tvalid;
    logic        echo_m_tready;
    logic        echo_m_tlast;
    logic        echo_cpi_done;
    logic [31:0] echo_cpi_count;
    logic        echo_busy;

    sv_radar_echo_gen #(
        .N_RANGE         (N_RANGE),
        .M_PULSES        (M_PULSES),
        .N_TARGETS       (N_TARGETS),
        .DATA_W          (DATA_W),
        .MAX_DSP_TARGETS (MAX_DSP_TARGETS),
        .PRNG_SEED       (DEFAULT_SEED)
    ) u_echo_gen (
        .clk           (aclk),
        .rst_n         (core_rst_n),
        .start_cpi     (echo_start_pulse && !soft_rst_pulse),
        .continuous    (reg_echo_cont),
        .prng_reseed   (seed_wr_pulse || soft_rst_d1),
        .prng_seed     (reg_echo_seed),
        .tgt_enable    (reg_echo_clut[19:16]),
        .tgt_phase_r   (tgt_phase_r_vec),
        .tgt_phase_d   (tgt_phase_d_vec),
        .tgt_amp       (tgt_amp_vec),
        .noise_amp     (reg_echo_noise[15:0]),
        .noise_shift   (reg_echo_noise[19:16]),
        .clutter_amp   (reg_echo_clut[15:0]),
        .m_axis_tdata  (echo_m_tdata),
        .m_axis_tvalid (echo_m_tvalid),
        .m_axis_tready (echo_m_tready),
        .m_axis_tlast  (echo_m_tlast),
        .cpi_done      (echo_cpi_done),
        .cpi_count     (echo_cpi_count),
        .busy          (echo_busy)
    );

    // ------------------------------------------------------------------------
    // 3. 2:1 AXI4-Stream Input Mux -> sv_radar_rdm_cfar_top
    // ------------------------------------------------------------------------
    logic [31:0] pipe_s_tdata;
    logic        pipe_s_tvalid;
    logic        pipe_s_tready;
    logic        pipe_s_tlast;

    assign pipe_s_tdata  = reg_src_sel ? s_axis_tdata  : echo_m_tdata;
    assign pipe_s_tvalid = reg_src_sel ? s_axis_tvalid : echo_m_tvalid;
    assign pipe_s_tlast  = reg_src_sel ? s_axis_tlast  : echo_m_tlast;

    assign s_axis_tready = reg_src_sel ? pipe_s_tready : 1'b0;
    assign echo_m_tready = reg_src_sel ? 1'b0          : pipe_s_tready;

    logic                      rdm_valid;
    logic [R_W-1:0]            rdm_range_bin;
    logic [D_W-1:0]            rdm_doppler_bin;
    logic signed [DATA_W-1:0]  rdm_i;
    logic signed [DATA_W-1:0]  rdm_q;
    logic [31:0]               rdm_power;

    logic                      det_valid;
    logic [R_W-1:0]            det_range_bin;
    logic [D_W-1:0]            det_doppler_bin;
    logic [31:0]               det_cut_power;
    logic [31:0]               det_noise_est;

    logic                      rdm_cpi_done;
    logic [31:0]               rdm_cpi_count;
    logic [15:0]               rdm_det_count_raw;
    logic                      rdm_busy;

    sv_radar_rdm_cfar_top #(
        .N_RANGE  (N_RANGE),
        .M_PULSES (M_PULSES),
        .DATA_W   (DATA_W),
        .GUARD_W  (GUARD_W),
        .G_R      (G_R),
        .G_D      (G_D),
        .T_R      (T_R),
        .T_D      (T_D)
    ) u_rdm_cfar (
        .clk             (aclk),
        .rst_n           (core_rst_n),
        .win_range_en    (reg_win_range_en),
        .win_doppler_en  (reg_win_doppler_en),
        .mti_en          (reg_mti_en),
        .cfar_alpha_q8   (reg_cfar_cfg[15:0]),
        .cfar_nms_en     (reg_cfar_nms_en),
        .cfar_mode       (reg_cfar_cfg[18:17]),
        .s_axis_tdata    (pipe_s_tdata),
        .s_axis_tvalid   (pipe_s_tvalid),
        .s_axis_tready   (pipe_s_tready),
        .s_axis_tlast    (pipe_s_tlast),
        .rdm_valid       (rdm_valid),
        .rdm_range_bin   (rdm_range_bin),
        .rdm_doppler_bin (rdm_doppler_bin),
        .rdm_i           (rdm_i),
        .rdm_q           (rdm_q),
        .rdm_power       (rdm_power),
        .det_valid       (det_valid),
        .det_range_bin   (det_range_bin),
        .det_doppler_bin (det_doppler_bin),
        .det_cut_power   (det_cut_power),
        .det_noise_est   (det_noise_est),
        .cpi_done        (rdm_cpi_done),
        .cpi_count       (rdm_cpi_count),
        .det_count       (rdm_det_count_raw),
        .busy            (rdm_busy)
    );

    // Minimum-power floor filter applied to CFAR detections
    logic        det_pass;
    logic [31:0] det_meta_cur;
    assign det_pass     = det_valid && (det_cut_power >= reg_cfar_min_pow);
    assign det_meta_cur = {rdm_cpi_count[7:0], 12'(det_doppler_bin), 12'(det_range_bin)};

    // Per-CPI filtered detection counter (latched on rdm_cpi_done)
    logic [15:0] cpi_det_running;
    logic [15:0] last_cpi_det_count;

    always_ff @(posedge aclk) begin
        if (!core_rst_n) begin
            cpi_det_running    <= 16'd0;
            last_cpi_det_count <= 16'd0;
        end else begin
            if (rdm_cpi_done) begin
                last_cpi_det_count <= cpi_det_running;
                cpi_det_running    <= det_pass ? 16'd1 : 16'd0;
            end else if (det_pass) begin
                cpi_det_running    <= cpi_det_running + 16'd1;
            end
        end
    end

    // ------------------------------------------------------------------------
    // 4. 64-Entry AXI4-Lite CFAR Detection FIFO Mailbox (Always Active)
    //    Non-destructive peek at 0x90/0x94/0x98 + explicit W1P pop at 0x9C.
    // ------------------------------------------------------------------------
    (* ram_style = "distributed" *) logic [95:0] det_fifo_mem [0:DET_FIFO_DEPTH-1];
    logic [DET_FIFO_AW:0] det_wr_ptr;
    logic [DET_FIFO_AW:0] det_rd_ptr;
    logic [DET_FIFO_AW:0] det_fifo_count;
    logic                 det_fifo_empty;
    logic                 det_fifo_full;
    logic                 det_fifo_overflow;

    assign det_fifo_empty = (det_fifo_count == '0);
    assign det_fifo_full  = (det_fifo_count == (DET_FIFO_AW+1)'(DET_FIFO_DEPTH));

    logic det_do_pop;
    logic det_do_push;
    assign det_do_pop  = det_pop_pulse && !det_fifo_empty;
    assign det_do_push = det_pass && (!det_fifo_full || det_do_pop);

    always_ff @(posedge aclk) begin
        if (!core_rst_n || det_clear_pulse) begin
            det_wr_ptr        <= '0;
            det_rd_ptr        <= '0;
            det_fifo_count    <= '0;
            det_fifo_overflow <= 1'b0;
        end else begin
            if (det_do_push) begin
                det_fifo_mem[det_wr_ptr[DET_FIFO_AW-1:0]] <= {det_meta_cur, det_cut_power, det_noise_est};
                det_wr_ptr <= det_wr_ptr + (DET_FIFO_AW+1)'(1);
            end else if (det_pass && det_fifo_full) begin
                det_fifo_overflow <= 1'b1;
            end

            if (det_do_pop) begin
                det_rd_ptr <= det_rd_ptr + (DET_FIFO_AW+1)'(1);
            end

            case ({det_do_push, det_do_pop})
                2'b10:   det_fifo_count <= det_fifo_count + (DET_FIFO_AW+1)'(1);
                2'b01:   det_fifo_count <= det_fifo_count - (DET_FIFO_AW+1)'(1);
                default: det_fifo_count <= det_fifo_count;
            endcase
        end
    end

    logic [95:0] det_head_entry;
    logic [31:0] det_head_meta;
    logic [31:0] det_head_pow;
    logic [31:0] det_head_noise;

    assign det_head_entry = det_fifo_empty ? 96'd0 : det_fifo_mem[det_rd_ptr[DET_FIFO_AW-1:0]];
    assign det_head_meta  = det_head_entry[95:64];
    assign det_head_pow   = det_head_entry[63:32];
    assign det_head_noise = det_head_entry[31:0];

    // ------------------------------------------------------------------------
    // 5. DMA S2MM Output Plane A: Full RDM Power Frame (dma_out_mode == 0)
    //    2048-deep SDP BRAM FWFT FIFO (2x RAMB36E2) with 2-stage output reg
    //    for zero-bubble II=1 throughput and strict AXI4-Stream hold-stability.
    // ------------------------------------------------------------------------
    logic rdm_is_last;
    assign rdm_is_last = (rdm_range_bin == R_W'(N_RANGE - 1)) &&
                         (rdm_doppler_bin == D_W'(M_PULSES - 1));

    (* ram_style = "block" *) logic [32:0] rdm_fifo_mem [0:RDM_FIFO_DEPTH-1];
    logic [RDM_FIFO_AW:0] rdm_wr_ptr;
    logic [RDM_FIFO_AW:0] rdm_rd_ptr;
    logic                 rdm_ram_empty;
    logic                 rdm_ram_full;
    logic                 rdm_push_req;
    logic                 rdm_fifo_we;

    assign rdm_ram_empty = (rdm_wr_ptr == rdm_rd_ptr);
    assign rdm_ram_full  = (rdm_wr_ptr[RDM_FIFO_AW] != rdm_rd_ptr[RDM_FIFO_AW]) &&
                           (rdm_wr_ptr[RDM_FIFO_AW-1:0] == rdm_rd_ptr[RDM_FIFO_AW-1:0]);
    assign rdm_push_req  = rdm_valid && !reg_dma_out_mode;
    assign rdm_fifo_we   = rdm_push_req && !rdm_ram_full;

    // 2-stage BRAM FWFT output pipeline (s1 = BRAM dout, s2 = m_axis output reg)
    logic        rdm_s1_valid;
    logic [32:0] rdm_s1_data;
    logic        rdm_s2_valid;
    logic [32:0] rdm_s2_data;

    logic rdm_out_ready;
    logic rdm_s2_ready;
    logic rdm_s1_ready;
    logic rdm_ram_re;

    assign rdm_out_ready = !reg_dma_out_mode && m_axis_tready;
    assign rdm_s2_ready  = !rdm_s2_valid || rdm_out_ready;
    assign rdm_s1_ready  = !rdm_s1_valid || rdm_s2_ready;
    assign rdm_ram_re    = !rdm_ram_empty && rdm_s1_ready;

    // Reset-free SDP BRAM process (Vivado 2024.2 RAMB36E2 inference)
    always_ff @(posedge aclk) begin
        if (rdm_fifo_we) begin
            rdm_fifo_mem[rdm_wr_ptr[RDM_FIFO_AW-1:0]] <= {rdm_is_last, rdm_power};
        end
        if (rdm_ram_re) begin
            rdm_s1_data <= rdm_fifo_mem[rdm_rd_ptr[RDM_FIFO_AW-1:0]];
        end
    end

    logic rdm_tx_ovf;
    always_ff @(posedge aclk) begin
        if (!core_rst_n) begin
            rdm_wr_ptr   <= '0;
            rdm_rd_ptr   <= '0;
            rdm_s1_valid <= 1'b0;
            rdm_s2_valid <= 1'b0;
            rdm_s2_data  <= 33'd0;
            rdm_tx_ovf   <= 1'b0;
        end else begin
            if (rdm_fifo_we) begin
                rdm_wr_ptr <= rdm_wr_ptr + (RDM_FIFO_AW+1)'(1);
            end else if (rdm_push_req && rdm_ram_full) begin
                rdm_tx_ovf <= 1'b1;
            end

            if (rdm_ram_re) begin
                rdm_rd_ptr   <= rdm_rd_ptr + (RDM_FIFO_AW+1)'(1);
                rdm_s1_valid <= 1'b1;
            end else if (rdm_s2_ready) begin
                rdm_s1_valid <= 1'b0;
            end

            if (rdm_s2_ready) begin
                rdm_s2_valid <= rdm_s1_valid;
                if (rdm_s1_valid) begin
                    rdm_s2_data <= rdm_s1_data;
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // 6. DMA S2MM Output Plane B: Sparse CFAR Packet Stream (dma_out_mode == 1)
    //    1-detection lookahead tags `tlast` onto the exact final detection of
    //    each CPI, or emits sentinel [32'hFFFF_FFFF, 32'h0000_0000] if 0 dets.
    // ------------------------------------------------------------------------
    (* ram_style = "distributed" *) logic [64:0] sp_fifo_mem [0:SP_FIFO_DEPTH-1];
    logic [SP_FIFO_AW:0] sp_wr_ptr;
    logic [SP_FIFO_AW:0] sp_rd_ptr;
    logic                sp_fifo_empty;
    logic                sp_fifo_full;
    logic                sp_tx_ovf;

    assign sp_fifo_empty = (sp_wr_ptr == sp_rd_ptr);
    assign sp_fifo_full  = (sp_wr_ptr[SP_FIFO_AW] != sp_rd_ptr[SP_FIFO_AW]) &&
                           (sp_wr_ptr[SP_FIFO_AW-1:0] == sp_rd_ptr[SP_FIFO_AW-1:0]);

    // 1-detection lookahead holding register
    logic        sp_hold_valid;
    logic [31:0] sp_hold_meta;
    logic [31:0] sp_hold_pow;

    // Registered 2-word serializer -> m_axis
    logic        sp_out_valid;
    logic [31:0] sp_out_data;
    logic        sp_out_last;
    logic        sp_phase;      // 0 = pop next entry & send word0; 1 = send stashed word1
    logic [31:0] sp_pend_pow;
    logic        sp_pend_last;

    logic        sp_out_ready;
    assign sp_out_ready = reg_dma_out_mode && m_axis_tready;

    logic [64:0] sp_head;
    assign sp_head = sp_fifo_mem[sp_rd_ptr[SP_FIFO_AW-1:0]];

    always_ff @(posedge aclk) begin
        if (!core_rst_n) begin
            sp_wr_ptr     <= '0;
            sp_rd_ptr     <= '0;
            sp_tx_ovf     <= 1'b0;
            sp_hold_valid <= 1'b0;
            sp_hold_meta  <= 32'd0;
            sp_hold_pow   <= 32'd0;
            sp_out_valid  <= 1'b0;
            sp_out_data   <= 32'd0;
            sp_out_last   <= 1'b0;
            sp_phase      <= 1'b0;
            sp_pend_pow   <= 32'd0;
            sp_pend_last  <= 1'b0;
        end else begin
            // Write side: lookahead capture + CPI-end flush/sentinel
            if (reg_dma_out_mode) begin
                if (rdm_cpi_done) begin
                    if (!sp_fifo_full) begin
                        if (sp_hold_valid) begin
                            sp_fifo_mem[sp_wr_ptr[SP_FIFO_AW-1:0]] <= {1'b1, sp_hold_meta, sp_hold_pow};
                        end else begin
                            // 0-detection CPI sentinel: word0=0xFFFF_FFFF, word1=0x0000_0000 (tlast=1)
                            sp_fifo_mem[sp_wr_ptr[SP_FIFO_AW-1:0]] <= {1'b1, 32'hFFFF_FFFF, 32'h0000_0000};
                        end
                        sp_wr_ptr <= sp_wr_ptr + (SP_FIFO_AW+1)'(1);
                    end else begin
                        sp_tx_ovf <= 1'b1;
                    end
                    // Note: det_pass is guaranteed 0 on rdm_cpi_done (1 cycle after last det_valid)
                    sp_hold_valid <= 1'b0;
                end else if (det_pass) begin
                    if (sp_hold_valid) begin
                        if (!sp_fifo_full) begin
                            sp_fifo_mem[sp_wr_ptr[SP_FIFO_AW-1:0]] <= {1'b0, sp_hold_meta, sp_hold_pow};
                            sp_wr_ptr <= sp_wr_ptr + (SP_FIFO_AW+1)'(1);
                        end else begin
                            sp_tx_ovf <= 1'b1;
                        end
                    end
                    sp_hold_valid <= 1'b1;
                    sp_hold_meta  <= det_meta_cur;
                    sp_hold_pow   <= det_cut_power;
                end
            end else begin
                sp_hold_valid <= 1'b0;
            end

            // Read side: 2-word serializer with registered AXI4-Stream outputs
            if (!sp_out_valid || sp_out_ready) begin
                if (sp_phase) begin
                    sp_out_valid <= 1'b1;
                    sp_out_data  <= sp_pend_pow;
                    sp_out_last  <= sp_pend_last;
                    sp_phase     <= 1'b0;
                end else if (!sp_fifo_empty) begin
                    sp_out_valid <= 1'b1;
                    sp_out_data  <= sp_head[63:32];
                    sp_out_last  <= 1'b0;
                    sp_pend_pow  <= sp_head[31:0];
                    sp_pend_last <= sp_head[64];
                    sp_phase     <= 1'b1;
                    sp_rd_ptr    <= sp_rd_ptr + (SP_FIFO_AW+1)'(1);
                end else begin
                    sp_out_valid <= 1'b0;
                    sp_out_last  <= 1'b0;
                end
            end
        end
    end

    // Final AXI4-Stream Master Output Mux
    assign m_axis_tdata  = reg_dma_out_mode ? sp_out_data  : rdm_s2_data[31:0];
    assign m_axis_tvalid = reg_dma_out_mode ? sp_out_valid : rdm_s2_valid;
    assign m_axis_tlast  = reg_dma_out_mode ? sp_out_last  : rdm_s2_data[32];
    assign m_axis_tkeep  = 4'hF;

    // ------------------------------------------------------------------------
    // 7. AXI4-Lite Read Channel
    // ------------------------------------------------------------------------
    logic [31:0] status_word;
    logic [31:0] grid_info_word;
    logic        axis_tx_overflow;

    assign axis_tx_overflow = rdm_tx_ovf || sp_tx_ovf;
    assign status_word      = {
        last_cpi_det_count,
        8'(det_fifo_count),
        2'b00,
        axis_tx_overflow,
        det_fifo_overflow,
        det_fifo_full,
        det_fifo_empty,
        rdm_busy,
        echo_busy
    };
    assign grid_info_word   = {16'(N_RANGE), 16'(M_PULSES)};

    assign s_axi_arready = !s_axi_rvalid;
    assign s_axi_rresp   = 2'b00; // OKAY

    logic [5:0] rd_idx;
    assign rd_idx = s_axi_araddr[7:2];

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_rvalid <= 1'b0;
            s_axi_rdata  <= 32'h0;
        end else begin
            if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end
            if (s_axi_arvalid && s_axi_arready) begin
                s_axi_rvalid <= 1'b1;
                case (rd_idx)
                    6'd0:  s_axi_rdata <= reg_ctrl;
                    6'd1:  s_axi_rdata <= reg_cfar_cfg;
                    6'd2:  s_axi_rdata <= reg_cfar_min_pow;
                    6'd3:  s_axi_rdata <= reg_echo_noise;
                    6'd4:  s_axi_rdata <= reg_echo_clut;
                    6'd5:  s_axi_rdata <= reg_tgt_phase_r[0];
                    6'd6:  s_axi_rdata <= reg_tgt_phase_d[0];
                    6'd7:  s_axi_rdata <= reg_tgt_amp[0];
                    6'd8:  s_axi_rdata <= reg_tgt_phase_r[1];
                    6'd9:  s_axi_rdata <= reg_tgt_phase_d[1];
                    6'd10: s_axi_rdata <= reg_tgt_amp[1];
                    6'd11: s_axi_rdata <= reg_tgt_phase_r[2];
                    6'd12: s_axi_rdata <= reg_tgt_phase_d[2];
                    6'd13: s_axi_rdata <= reg_tgt_amp[2];
                    6'd14: s_axi_rdata <= reg_tgt_phase_r[3];
                    6'd15: s_axi_rdata <= reg_tgt_phase_d[3];
                    6'd16: s_axi_rdata <= reg_tgt_amp[3];
                    6'd17: s_axi_rdata <= reg_echo_seed;
                    6'd32: s_axi_rdata <= status_word;       // 0x80 STATUS
                    6'd33: s_axi_rdata <= rdm_cpi_count;     // 0x84 CPI_COUNT
                    6'd34: s_axi_rdata <= echo_cpi_count;    // 0x88 ECHO_CPI_COUNT
                    6'd35: s_axi_rdata <= grid_info_word;    // 0x8C GRID_INFO
                    6'd36: s_axi_rdata <= det_head_meta;     // 0x90 DET_FIFO_META
                    6'd37: s_axi_rdata <= det_head_pow;      // 0x94 DET_FIFO_POW
                    6'd38: s_axi_rdata <= det_head_noise;    // 0x98 DET_FIFO_NOISE
                    6'd39: s_axi_rdata <= 32'h0000_0000;     // 0x9C DET_FIFO_POP (W1P)
                    6'd58: s_axi_rdata <= reg_scratch;       // 0xE8 SCRATCH
                    6'd59: s_axi_rdata <= VERSION_ID;        // 0xEC VERSION
                    default: s_axi_rdata <= 32'hDEAD_BEEF;
                endcase
            end
        end
    end

    // Tie off unused upper register bits / diagnostic taps cleanly for Verilator -Wall
    logic unused_ok;
    assign unused_ok = &{
        1'b0,
        wr_addr_eff[1:0],
        s_axi_araddr[1:0],
        reg_ctrl[31:8],
        reg_ctrl[5:4],
        reg_ctrl[2],
        reg_cfar_cfg[31:17],
        reg_echo_noise[31:20],
        reg_echo_clut[31:20],
        reg_tgt_amp[0][31:16],
        reg_tgt_amp[1][31:16],
        reg_tgt_amp[2][31:16],
        reg_tgt_amp[3][31:16],
        echo_cpi_done,
        rdm_i,
        rdm_q,
        rdm_det_count_raw
    };

endmodule
