// ============================================================================
// Module: tb_echo_to_rdm_cfar (Simulation-Only End-to-End Wiring Harness)
// Description:
//   Directly connects sv_radar_echo_gen AXI4-Stream master output to
//   sv_radar_rdm_cfar_top AXI4-Stream slave input with zero glue logic,
//   verifying plug-and-play compatibility for Milestone 2.3 radar_rf_axis_wrap.
// ============================================================================
`timescale 1ns / 1ps

module tb_echo_to_rdm_cfar #(
    parameter int N_RANGE   = 64,
    parameter int M_PULSES  = 32,
    parameter int N_TARGETS = 4
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // Echo generator controls
    input  logic                            start_cpi,
    input  logic                            continuous,
    input  logic                            prng_reseed,
    input  logic [31:0]                     prng_seed,
    input  logic [N_TARGETS-1:0]            tgt_enable,
    input  logic [N_TARGETS-1:0][31:0]      tgt_phase_r,
    input  logic [N_TARGETS-1:0][31:0]      tgt_phase_d,
    input  logic [N_TARGETS-1:0][15:0]      tgt_amp,
    input  logic [15:0]                     noise_amp,
    input  logic [3:0]                      noise_shift,
    input  logic [15:0]                     clutter_amp,

    // RDM + 2D CA-CFAR controls
    input  logic                            win_range_en,
    input  logic                            win_doppler_en,
    input  logic [15:0]                     cfar_alpha_q8,
    input  logic                            cfar_nms_en,

    // Observable RDM + CFAR outputs
    output logic                            rdm_valid,
    output logic [$clog2(N_RANGE)-1:0]      rdm_range_bin,
    output logic [$clog2(M_PULSES)-1:0]     rdm_doppler_bin,
    output logic signed [15:0]              rdm_i,
    output logic signed [15:0]              rdm_q,
    output logic [31:0]                     rdm_power,

    output logic                            det_valid,
    output logic [$clog2(N_RANGE)-1:0]      det_range_bin,
    output logic [$clog2(M_PULSES)-1:0]     det_doppler_bin,
    output logic [31:0]                     det_cut_power,
    output logic [31:0]                     det_noise_est,

    output logic                            echo_cpi_done,
    output logic [31:0]                     echo_cpi_count,
    output logic                            rdm_cpi_done,
    output logic [31:0]                     rdm_cpi_count,
    output logic [15:0]                     rdm_det_count
);

    logic [31:0] axis_tdata;
    logic        axis_tvalid;
    logic        axis_tready;
    logic        axis_tlast;
    logic        echo_busy;
    logic        rdm_busy;

    sv_radar_echo_gen #(
        .N_RANGE   (N_RANGE),
        .M_PULSES  (M_PULSES),
        .N_TARGETS (N_TARGETS)
    ) u_echo_gen (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_cpi     (start_cpi),
        .continuous    (continuous),
        .prng_reseed   (prng_reseed),
        .prng_seed     (prng_seed),
        .tgt_enable    (tgt_enable),
        .tgt_phase_r   (tgt_phase_r),
        .tgt_phase_d   (tgt_phase_d),
        .tgt_amp       (tgt_amp),
        .noise_amp     (noise_amp),
        .noise_shift   (noise_shift),
        .clutter_amp   (clutter_amp),
        .m_axis_tdata  (axis_tdata),
        .m_axis_tvalid (axis_tvalid),
        .m_axis_tready (axis_tready),
        .m_axis_tlast  (axis_tlast),
        .cpi_done      (echo_cpi_done),
        .cpi_count     (echo_cpi_count),
        .busy          (echo_busy)
    );

    sv_radar_rdm_cfar_top #(
        .N_RANGE  (N_RANGE),
        .M_PULSES (M_PULSES)
    ) u_rdm_cfar (
        .clk             (clk),
        .rst_n           (rst_n),
        .win_range_en    (win_range_en),
        .win_doppler_en  (win_doppler_en),
        .mti_en          (1'b0),
        .cfar_alpha_q8   (cfar_alpha_q8),
        .cfar_nms_en     (cfar_nms_en),
        .cfar_mode       (2'd0),
        .s_axis_tdata    (axis_tdata),
        .s_axis_tvalid   (axis_tvalid),
        .s_axis_tready   (axis_tready),
        .s_axis_tlast    (axis_tlast),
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
        .det_count       (rdm_det_count),
        .busy            (rdm_busy)
    );

    logic unused_ok;
    assign unused_ok = &{1'b0, echo_busy, rdm_busy};

endmodule
