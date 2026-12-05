// ============================================================================
// Module: tb_hil_wire_link
// Description:
//   Dual-clock board-to-board testbench wrapper connecting two independent
//   sv_hil_wire_link instances (Board A on clk_a, Board B on clk_b) through
//   a physical jumper wire fault injector (bit-flip masks & frame glitch).
// ============================================================================
`timescale 1ns / 1ps

module tb_hil_wire_link #(
    parameter int FIFO_ADDR_W       = 4,
    parameter int RX_USE_ASYNC_FIFO = 1
) (
    // Board A clock/reset & config
    input  logic                   clk_a,
    input  logic                   rst_a_n,
    input  logic [7:0]             a_clk_div_cfg,
    input  logic                   a_async_free_run_en,
    input  logic [FIFO_ADDR_W:0]   a_prefill_watermark,
    input  logic                   a_clear_stats,

    input  logic                   a_tx_valid,
    output logic                   a_tx_ready,
    input  logic signed [23:0]     a_tx_ch0,
    input  logic signed [23:0]     a_tx_ch1,

    input  logic                   a_rx_consume_en,
    output logic                   a_rx_valid,
    output logic                   a_rx_held,
    output logic signed [23:0]     a_rx_ch0,
    output logic signed [23:0]     a_rx_ch1,
    output logic [3:0]             a_rx_seq,
    output logic                   a_elastic_locked,
    output logic [31:0]            a_tx_frame_cnt,
    output logic [31:0]            a_rx_ok_cnt,
    output logic [31:0]            a_crc_err_cnt,
    output logic [31:0]            a_frame_err_cnt,
    output logic [31:0]            a_seq_gap_cnt,
    output logic [31:0]            a_rx_ovf_cnt,
    output logic [31:0]            a_rx_udf_cnt,
    output logic [FIFO_ADDR_W:0]   a_rx_fifo_level,

    // Board B clock/reset & config
    input  logic                   clk_b,
    input  logic                   rst_b_n,
    input  logic [7:0]             b_clk_div_cfg,
    input  logic                   b_async_free_run_en,
    input  logic [FIFO_ADDR_W:0]   b_prefill_watermark,
    input  logic                   b_clear_stats,

    input  logic                   b_tx_valid,
    output logic                   b_tx_ready,
    input  logic signed [23:0]     b_tx_ch0,
    input  logic signed [23:0]     b_tx_ch1,

    input  logic                   b_rx_consume_en,
    output logic                   b_rx_valid,
    output logic                   b_rx_held,
    output logic signed [23:0]     b_rx_ch0,
    output logic signed [23:0]     b_rx_ch1,
    output logic [3:0]             b_rx_seq,
    output logic                   b_elastic_locked,
    output logic [31:0]            b_tx_frame_cnt,
    output logic [31:0]            b_rx_ok_cnt,
    output logic [31:0]            b_crc_err_cnt,
    output logic [31:0]            b_frame_err_cnt,
    output logic [31:0]            b_seq_gap_cnt,
    output logic [31:0]            b_rx_ovf_cnt,
    output logic [31:0]            b_rx_udf_cnt,
    output logic [FIFO_ADDR_W:0]   b_rx_fifo_level,

    // Physical wire fault injection controls
    input  logic [1:0]             a2b_corrupt_mask,
    input  logic                   a2b_force_frame_low,
    input  logic [1:0]             b2a_corrupt_mask,
    input  logic                   b2a_force_frame_low,

    // Observable physical wire signals (for waveform capture)
    output logic                   wire_a2b_clk,
    output logic                   wire_a2b_frame,
    output logic [1:0]             wire_a2b_data,
    output logic                   wire_b2a_clk,
    output logic                   wire_b2a_frame,
    output logic [1:0]             wire_b2a_data
);

    logic       a_tx_clk, a_tx_frame;
    logic [1:0] a_tx_data;
    logic       b_tx_clk, b_tx_frame;
    logic [1:0] b_tx_data;

    assign wire_a2b_clk   = a_tx_clk;
    assign wire_a2b_frame = a_tx_frame & ~a2b_force_frame_low;
    assign wire_a2b_data  = a_tx_data ^ a2b_corrupt_mask;

    assign wire_b2a_clk   = b_tx_clk;
    assign wire_b2a_frame = b_tx_frame & ~b2a_force_frame_low;
    assign wire_b2a_data  = b_tx_data ^ b2a_corrupt_mask;

    sv_hil_wire_link #(
        .FIFO_ADDR_W       (FIFO_ADDR_W),
        .RX_USE_ASYNC_FIFO (RX_USE_ASYNC_FIFO)
    ) u_board_a (
        .clk               (clk_a),
        .rst_n             (rst_a_n),
        .clk_div_cfg       (a_clk_div_cfg),
        .async_free_run_en (a_async_free_run_en),
        .prefill_watermark (a_prefill_watermark),
        .clear_stats       (a_clear_stats),
        .tx_valid          (a_tx_valid),
        .tx_ready          (a_tx_ready),
        .tx_ch0            (a_tx_ch0),
        .tx_ch1            (a_tx_ch1),
        .rx_consume_en     (a_rx_consume_en),
        .rx_valid          (a_rx_valid),
        .rx_held           (a_rx_held),
        .rx_ch0            (a_rx_ch0),
        .rx_ch1            (a_rx_ch1),
        .rx_seq            (a_rx_seq),
        .elastic_locked    (a_elastic_locked),
        .wire_tx_clk       (a_tx_clk),
        .wire_tx_frame     (a_tx_frame),
        .wire_tx_data      (a_tx_data),
        .wire_rx_clk       (wire_b2a_clk),
        .wire_rx_frame     (wire_b2a_frame),
        .wire_rx_data      (wire_b2a_data),
        .tx_frame_cnt      (a_tx_frame_cnt),
        .rx_ok_cnt         (a_rx_ok_cnt),
        .crc_err_cnt       (a_crc_err_cnt),
        .frame_err_cnt     (a_frame_err_cnt),
        .seq_gap_cnt       (a_seq_gap_cnt),
        .rx_ovf_cnt        (a_rx_ovf_cnt),
        .rx_udf_cnt        (a_rx_udf_cnt),
        .rx_fifo_level     (a_rx_fifo_level)
    );

    sv_hil_wire_link #(
        .FIFO_ADDR_W       (FIFO_ADDR_W),
        .RX_USE_ASYNC_FIFO (RX_USE_ASYNC_FIFO)
    ) u_board_b (
        .clk               (clk_b),
        .rst_n             (rst_b_n),
        .clk_div_cfg       (b_clk_div_cfg),
        .async_free_run_en (b_async_free_run_en),
        .prefill_watermark (b_prefill_watermark),
        .clear_stats       (b_clear_stats),
        .tx_valid          (b_tx_valid),
        .tx_ready          (b_tx_ready),
        .tx_ch0            (b_tx_ch0),
        .tx_ch1            (b_tx_ch1),
        .rx_consume_en     (b_rx_consume_en),
        .rx_valid          (b_rx_valid),
        .rx_held           (b_rx_held),
        .rx_ch0            (b_rx_ch0),
        .rx_ch1            (b_rx_ch1),
        .rx_seq            (b_rx_seq),
        .elastic_locked    (b_elastic_locked),
        .wire_tx_clk       (b_tx_clk),
        .wire_tx_frame     (b_tx_frame),
        .wire_tx_data      (b_tx_data),
        .wire_rx_clk       (wire_a2b_clk),
        .wire_rx_frame     (wire_a2b_frame),
        .wire_rx_data      (wire_a2b_data),
        .tx_frame_cnt      (b_tx_frame_cnt),
        .rx_ok_cnt         (b_rx_ok_cnt),
        .crc_err_cnt       (b_crc_err_cnt),
        .frame_err_cnt     (b_frame_err_cnt),
        .seq_gap_cnt       (b_seq_gap_cnt),
        .rx_ovf_cnt        (b_rx_ovf_cnt),
        .rx_udf_cnt        (b_rx_udf_cnt),
        .rx_fifo_level     (b_rx_fifo_level)
    );

endmodule
