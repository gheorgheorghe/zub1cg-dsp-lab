// =============================================================================
// sonar_hil_axis_wrap.sv
// Stage 4: ZUBoard 1CG Swappable DSP Slot Wrapper (AXI4-Lite + AXI4-Stream)
//
// Wraps sonar_channel_hil (multipath + Farrow fractional delay + sv_nco_cordic
// Doppler rotator) -> sonar_dfe_ipnlms (96-tap sparse IPNLMS-DFE + 2nd-order
// PLL) behind sv_axil_slave_if so eigenray parameters can be updated atomically
// over GbE (lwIP UDP -> AXI-Lite) without split-register tear.
//
// Register Map (ADDR_W = 8, 256B, base = 0x8001_0000):
//   0x00 CTRL             [0]=dfe_enable, [1]=train_en, [2]=weights_clear (W1P)
//   0x04 STATUS (RO)      [31:16]=16'h504A, [15:8]=NUM_RAYS, [0]=dfe_enable
//   0x08 RAY_SELECT       [2:0]=ray_idx, [31]=ray_en
//   0x0C RAY_DELAY        [27:16]=delay_int (12b), [15:0]=delay_frac (Q0.16)
//   0x10 RAY_DELAY_STEP   [15:0]=signed delay_step (Q0.16/sample)
//   0x14 RAY_GAIN         [31:16]=gain_im (Q1.15), [15:0]=gain_re (Q1.15)
//   0x18 RAY_DOPPLER_WORD [31:0]=doppler_word (COMMITS all shadow ray regs!)
//   0x1C TRAIN_SYM        [31:0]={Q_q15, I_q15} training symbol reference
//   0x20 DFE_PLL_FREQ(RO) [31:0]=signed PLL frequency word
//   0x24 DFE_ERR_SQ  (RO) [31:0]=squared equalizer error
// =============================================================================

`timescale 1ns/1ps

module sonar_hil_axis_wrap #(
    parameter int NUM_RAYS    = 8,
    parameter int DELAY_DEPTH = 4096,
    parameter int N_FF        = 15,
    parameter int N_FB        = 128
) (
    input  logic        aclk,
    input  logic        aresetn,

    // AXI4-Lite Slave Control Plane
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

    // AXI4-Stream Data Plane (MM2S TX -> Channel HIL -> DFE -> S2MM RX)
    input  logic [31:0] s_axis_tdata,
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic        s_axis_tlast,

    output logic [31:0] m_axis_tdata,
    output logic        m_axis_tvalid,
    input  logic        m_axis_tready,
    output logic        m_axis_tlast
);

    localparam int RAY_W   = (NUM_RAYS > 1) ? $clog2(NUM_RAYS) : 1;
    localparam int DELAY_W = $clog2(DELAY_DEPTH);

    // -------------------------------------------------------------------------
    // AXI4-Lite Adapter
    // -------------------------------------------------------------------------
    logic        wr_en;
    logic [7:0]  wr_addr;
    logic [31:0] wr_data;
    logic [3:0]  wr_strb;
    logic        rd_en;
    logic [7:0]  rd_addr;
    logic [31:0] rd_data;

    sv_axil_slave_if #(
        .ADDR_W  (8),
        .PIPE_WR (1'b0)
    ) u_axil (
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
        .wr_en         (wr_en),
        .wr_addr       (wr_addr),
        .wr_data       (wr_data),
        .wr_strb       (wr_strb),
        .rd_en         (rd_en),
        .rd_addr       (rd_addr),
        .rd_data       (rd_data)
    );

    // Keep unused wr_strb / rd_en / byte-offset bits clean for -Wall
    logic _unused_ok;
    assign _unused_ok = &{1'b0, wr_strb, rd_en, wr_addr[1:0], rd_addr[1:0]};

    // -------------------------------------------------------------------------
    // Shadow Registers & Atomic Commit on 0x18 (RAY_DOPPLER_WORD)
    // -------------------------------------------------------------------------
    logic               reg_dfe_enable;
    logic               reg_train_en;
    logic               reg_weights_clear;
    logic [RAY_W-1:0]   sh_ray_idx;
    logic               sh_ray_en;
    logic [DELAY_W-1:0] sh_delay_int;
    logic [15:0]        sh_delay_frac;
    logic signed [15:0] sh_delay_step;
    logic signed [15:0] sh_gain_re;
    logic signed [15:0] sh_gain_im;
    logic [31:0]        sh_doppler_word;
    logic               cfg_commit_pulse;
    logic [31:0]        reg_train_sym;

    logic signed [31:0] dfe_pll_freq;
    logic [31:0]        dfe_err_sq;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            reg_dfe_enable    <= 1'b0;
            reg_train_en      <= 1'b0;
            reg_weights_clear <= 1'b0;
            sh_ray_idx        <= '0;
            sh_ray_en         <= 1'b0;
            sh_delay_int      <= '0;
            sh_delay_frac     <= 16'd0;
            sh_delay_step     <= 16'sd0;
            sh_gain_re        <= 16'sd0;
            sh_gain_im        <= 16'sd0;
            sh_doppler_word   <= 32'd0;
            cfg_commit_pulse  <= 1'b0;
            reg_train_sym     <= 32'd0;
        end else begin
            reg_weights_clear <= 1'b0;
            cfg_commit_pulse  <= 1'b0;

            if (wr_en) begin
                case (wr_addr[7:2])
                    6'h00: begin // 0x00 CTRL
                        reg_dfe_enable    <= wr_data[0];
                        reg_train_en      <= wr_data[1];
                        reg_weights_clear <= wr_data[2];
                    end
                    6'h02: begin // 0x08 RAY_SELECT
                        sh_ray_idx <= wr_data[RAY_W-1:0];
                        sh_ray_en  <= wr_data[31];
                    end
                    6'h03: begin // 0x0C RAY_DELAY
                        sh_delay_int  <= wr_data[16 + DELAY_W - 1 : 16];
                        sh_delay_frac <= wr_data[15:0];
                    end
                    6'h04: begin // 0x10 RAY_DELAY_STEP
                        sh_delay_step <= signed'(wr_data[15:0]);
                    end
                    6'h05: begin // 0x14 RAY_GAIN
                        sh_gain_re <= signed'(wr_data[15:0]);
                        sh_gain_im <= signed'(wr_data[31:16]);
                    end
                    6'h06: begin // 0x18 RAY_DOPPLER_WORD -> atomic commit
                        sh_doppler_word  <= wr_data;
                        cfg_commit_pulse <= 1'b1;
                    end
                    6'h07: begin // 0x1C TRAIN_SYM
                        reg_train_sym <= wr_data;
                    end
                    default: ;
                endcase
            end
        end
    end

    always_comb begin
        case (rd_addr[7:2])
            6'h00:   rd_data = {30'd0, reg_train_en, reg_dfe_enable};
            6'h01:   rd_data = {16'h504A, 8'(NUM_RAYS), 7'd0, reg_dfe_enable};
            6'h02:   rd_data = {sh_ray_en, {(31-RAY_W){1'b0}}, sh_ray_idx};
            6'h03:   rd_data = {{(16-DELAY_W){1'b0}}, sh_delay_int, sh_delay_frac};
            6'h04:   rd_data = {{16{sh_delay_step[15]}}, sh_delay_step};
            6'h05:   rd_data = {sh_gain_im, sh_gain_re};
            6'h06:   rd_data = sh_doppler_word;
            6'h07:   rd_data = reg_train_sym;
            6'h08:   rd_data = unsigned'(dfe_pll_freq);
            6'h09:   rd_data = dfe_err_sq;
            default: rd_data = 32'hDEAD_BEEF;
        endcase
    end

    // -------------------------------------------------------------------------
    // Stage 4 Pipeline: sonar_channel_hil -> sonar_dfe_ipnlms
    // -------------------------------------------------------------------------
    logic [31:0] ch_tdata;
    logic        ch_tvalid;
    logic        ch_tready;
    logic        ch_tlast;

    sonar_channel_hil #(
        .NUM_RAYS    (NUM_RAYS),
        .DELAY_DEPTH (DELAY_DEPTH)
    ) u_channel_hil (
        .clk              (aclk),
        .rst_n            (aresetn),
        .cfg_wr_en        (cfg_commit_pulse),
        .cfg_ray_idx      (sh_ray_idx),
        .cfg_delay_int    (sh_delay_int),
        .cfg_delay_frac   (sh_delay_frac),
        .cfg_delay_step   (sh_delay_step),
        .cfg_gain_re      (sh_gain_re),
        .cfg_gain_im      (sh_gain_im),
        .cfg_doppler_word (sh_doppler_word),
        .cfg_ray_en       (sh_ray_en),
        .s_axis_tdata     (s_axis_tdata),
        .s_axis_tvalid    (s_axis_tvalid),
        .s_axis_tready    (s_axis_tready),
        .s_axis_tlast     (s_axis_tlast),
        .m_axis_tdata     (ch_tdata),
        .m_axis_tvalid    (ch_tvalid),
        .m_axis_tready    (ch_tready),
        .m_axis_tlast     (ch_tlast)
    );

    sonar_dfe_ipnlms #(
        .N_FF (N_FF),
        .N_FB (N_FB)
    ) u_dfe (
        .clk           (aclk),
        .rst_n         (aresetn),
        .dfe_enable    (reg_dfe_enable),
        .train_en      (reg_train_en),
        .s_train_tdata (reg_train_sym),
        .weights_clear (reg_weights_clear),
        .s_axis_tdata  (ch_tdata),
        .s_axis_tvalid (ch_tvalid),
        .s_axis_tready (ch_tready),
        .s_axis_tlast  (ch_tlast),
        .m_axis_tdata  (m_axis_tdata),
        .m_axis_tvalid (m_axis_tvalid),
        .m_axis_tready (m_axis_tready),
        .m_axis_tlast  (m_axis_tlast),
        .pll_freq_out  (dfe_pll_freq),
        .err_sq_out    (dfe_err_sq)
    );

endmodule
