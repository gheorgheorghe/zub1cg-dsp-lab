// ============================================================================
// Module: sv_hil_wire_link
// Description:
//   2-bit Full-Duplex SDR Source-Synchronous Inter-FPGA Wire Link for
//   ZUBoard 1CG mikroBUS Click / Kria KV260 PMOD 3.3V CMOS headers.
//
//   Frame Format (60 bits = 30 SDR beats x 2 bits/beat, MSB-first):
//     [59:36] ch0  (24-bit signed, e.g. x_q22 or u_x_k)
//     [35:12] ch1  (24-bit signed, e.g. y_q22 or u_y_k)
//     [11:8]  seq  (4-bit rolling sequence counter 0..15)
//     [7:0]   crc8 (CRC-8/ATM poly 0x07, init 0x00 over [59:8])
//
//   Physical Timing:
//     TX updates wire_tx_frame & wire_tx_data[1:0] on the falling transition
//     of wire_tx_clk so data is center-aligned at RX's rising edge of
//     wire_rx_clk (180-degree setup/hold margin on flying jumper cables).
//
//   Dual-Clock Elasticity Modes:
//     async_free_run_en = 0 : Data-driven (slave-timed) HIL mode. Pops every
//                             valid frame immediately -> zero crystal slips.
//     async_free_run_en = 1 : Free-running plesiochronous mode. Prefills the
//                             elastic FIFO to prefill_watermark, then pops
//                             once per rx_consume_en pulse. Holds last valid
//                             sample on underflow (ZOH) and counts slips.
//
//   RX Clocking Option:
//     RX_USE_ASYNC_FIFO = 1 : True source-synchronous posedge wire_rx_clk into
//                             Gray-coded sv_async_fifo (up to 50 MHz wire clk;
//                             needs GC pin or CLOCK_DEDICATED_ROUTE FALSE).
//     RX_USE_ASYNC_FIFO = 0 : 100 MHz 2-FF oversampled edge detector into the
//                             same elastic FIFO (works on ANY non-GC mikroBUS
//                             or PMOD pin up to ~16 MHz wire clock).
// ============================================================================
`timescale 1ns / 1ps

module sv_hil_wire_link #(
    parameter int FIFO_ADDR_W       = 4,    // 16-frame elastic FIFO
    parameter int RX_USE_ASYNC_FIFO = 1
) (
    input  logic                   clk,               // Local PL clock (100 MHz nominal)
    input  logic                   rst_n,

    // Runtime configuration (AXI-Lite)
    input  logic [7:0]             clk_div_cfg,       // Wire clk = clk / (2*div); min 1 (50 MHz)
    input  logic                   async_free_run_en, // 0 = data-driven, 1 = elastic free-run
    input  logic [FIFO_ADDR_W:0]   prefill_watermark, // Midpoint watermark for mode 1 (e.g. 8)
    input  logic                   clear_stats,

    // Local TX interface (launch a 60-bit frame)
    input  logic                   tx_valid,
    output logic                   tx_ready,
    input  logic signed [23:0]     tx_ch0,
    input  logic signed [23:0]     tx_ch1,

    // Local RX interface
    input  logic                   rx_consume_en,     // Used only when async_free_run_en == 1
    output logic                   rx_valid,          // Pulse on new sample (or ZOH hold in mode 1)
    output logic                   rx_held,           // 1 if rx_valid reused previous sample (underflow)
    output logic signed [23:0]     rx_ch0,
    output logic signed [23:0]     rx_ch1,
    output logic [3:0]             rx_seq,
    output logic                   elastic_locked,

    // Physical 8-pin wire interface (+ GND)
    output logic                   wire_tx_clk,
    output logic                   wire_tx_frame,
    output logic [1:0]             wire_tx_data,

    input  logic                   wire_rx_clk,
    input  logic                   wire_rx_frame,
    input  logic [1:0]             wire_rx_data,

    // Live link telemetry counters (local clk domain)
    output logic [31:0]            tx_frame_cnt,
    output logic [31:0]            rx_ok_cnt,
    output logic [31:0]            crc_err_cnt,
    output logic [31:0]            frame_err_cnt,
    output logic [31:0]            seq_gap_cnt,
    output logic [31:0]            rx_ovf_cnt,
    output logic [31:0]            rx_udf_cnt,
    output logic [FIFO_ADDR_W:0]   rx_fifo_level
);

    // ------------------------------------------------------------------------
    // CRC-8/ATM (poly 0x07, MSB-first), 2 bits per wire clock cycle
    // ------------------------------------------------------------------------
    function automatic logic [7:0] crc8_step1(input logic [7:0] c, input logic d);
        logic fb;
        fb = c[7] ^ d;
        return {c[6:2], c[1] ^ fb, c[0] ^ fb, fb};
    endfunction

    function automatic logic [7:0] crc8_step2(input logic [7:0] c, input logic [1:0] din);
        logic [7:0] c1;
        c1 = crc8_step1(c, din[1]);
        return crc8_step1(c1, din[0]);
    endfunction

    // ========================================================================
    // 1. TX SERIALIZER (local clk domain, center-aligned forwarded clock)
    // ========================================================================
    logic [7:0] eff_div;
    assign eff_div = (clk_div_cfg == 8'd0) ? 8'd2 : clk_div_cfg;

    logic [7:0]  div_cnt;
    logic        tx_clk_reg;
    logic        tx_fall_tick; // Fires on cycle wire_tx_clk transitions 1 -> 0

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            div_cnt      <= 8'd0;
            tx_clk_reg   <= 1'b0;
            tx_fall_tick <= 1'b0;
        end else if (div_cnt >= (eff_div - 8'd1)) begin
            div_cnt      <= 8'd0;
            tx_clk_reg   <= ~tx_clk_reg;
            tx_fall_tick <= tx_clk_reg; // Was 1, becoming 0 -> launch next 2-bit symbol
        end else begin
            div_cnt      <= div_cnt + 8'd1;
            tx_fall_tick <= 1'b0;
        end
    end

    assign wire_tx_clk = tx_clk_reg;

    typedef enum logic [1:0] {
        TX_IDLE = 2'd0,
        TX_PAY  = 2'd1,
        TX_CRC  = 2'd2,
        TX_GAP  = 2'd3
    } tx_state_t;

    tx_state_t   tx_state;
    logic [51:0] tx_shift;
    logic [7:0]  tx_crc_acc;
    logic [7:0]  tx_crc_shift;
    logic [4:0]  tx_beat_cnt;
    logic [3:0]  tx_seq_cnt;
    logic        tx_pend_valid;
    logic [47:0] tx_pend_payload;

    assign tx_ready = !tx_pend_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tx_state        <= TX_IDLE;
            tx_shift        <= '0;
            tx_crc_acc      <= 8'h00;
            tx_crc_shift    <= 8'h00;
            tx_beat_cnt     <= 5'd0;
            tx_seq_cnt      <= 4'd0;
            tx_pend_valid   <= 1'b0;
            tx_pend_payload <= '0;
            wire_tx_frame   <= 1'b0;
            wire_tx_data    <= 2'b00;
            tx_frame_cnt    <= 32'd0;
        end else begin
            if (clear_stats) begin
                tx_frame_cnt <= 32'd0;
            end

            // Capture incoming local frame whenever pending slot is free
            if (tx_valid && tx_ready) begin
                tx_pend_valid   <= 1'b1;
                tx_pend_payload <= {tx_ch0, tx_ch1};
            end

            // Advance wire outputs on falling transition of wire_tx_clk
            if (tx_fall_tick) begin
                unique case (tx_state)
                    TX_IDLE: begin
                        wire_tx_frame <= 1'b0;
                        wire_tx_data  <= 2'b00;
                        if (tx_pend_valid) begin
                            logic [51:0] word_start;
                            logic [1:0]  first_sym;
                            word_start      = {tx_pend_payload, tx_seq_cnt};
                            first_sym       = word_start[51:50];
                            wire_tx_frame   <= 1'b1;
                            wire_tx_data    <= first_sym;
                            tx_shift        <= {word_start[49:0], 2'b00};
                            tx_crc_acc      <= crc8_step2(8'h00, first_sym);
                            tx_beat_cnt     <= 5'd1; // Beat 0 just launched
                            tx_seq_cnt      <= tx_seq_cnt + 4'd1;
                            tx_pend_valid   <= 1'b0;
                            tx_frame_cnt    <= tx_frame_cnt + 32'd1;
                            tx_state        <= TX_PAY;
                        end
                    end

                    TX_PAY: begin
                        logic [1:0] sym;
                        logic [7:0] next_crc;
                        sym           = tx_shift[51:50];
                        next_crc      = crc8_step2(tx_crc_acc, sym);
                        wire_tx_frame <= 1'b1;
                        wire_tx_data  <= sym;
                        tx_shift      <= {tx_shift[49:0], 2'b00};
                        tx_crc_acc    <= next_crc;
                        if (tx_beat_cnt == 5'd25) begin
                            // Beat 25 (last payload beat) just launched; CRC ready next
                            tx_crc_shift <= next_crc;
                            tx_beat_cnt  <= 5'd26;
                            tx_state     <= TX_CRC;
                        end else begin
                            tx_beat_cnt  <= tx_beat_cnt + 5'd1;
                        end
                    end

                    TX_CRC: begin
                        wire_tx_frame <= 1'b1;
                        wire_tx_data  <= tx_crc_shift[7:6];
                        tx_crc_shift  <= {tx_crc_shift[5:0], 2'b00};
                        if (tx_beat_cnt == 5'd29) begin
                            // Beat 29 (last CRC beat) just launched -> enforce >=1 idle gap
                            tx_beat_cnt <= 5'd0;
                            tx_state    <= TX_GAP;
                        end else begin
                            tx_beat_cnt <= tx_beat_cnt + 5'd1;
                        end
                    end

                    TX_GAP: begin
                        wire_tx_frame <= 1'b0;
                        wire_tx_data  <= 2'b00;
                        tx_state      <= TX_IDLE;
                    end
                endcase
            end
        end
    end

    // ========================================================================
    // 2. RX DESERIALIZER + CRC-8 CHECKER + ASYNC ELASTIC FIFO
    // ========================================================================
    logic        fifo_wr_clk;
    logic        fifo_wr_rst_n;
    logic        fifo_wr_en;
    logic [51:0] fifo_wr_data;
    logic        fifo_wr_full;
    logic        fifo_wr_ovf_tog;

    logic        crc_err_tog_rx;
    logic        frame_err_tog_rx;

    generate
        if (RX_USE_ASYNC_FIFO != 0) begin : gen_rx_src_sync
            // Synchronize reset release into wire_rx_clk domain
            (* ASYNC_REG = "TRUE" *) logic rx_rst_s1, rx_rst_s2;
            always_ff @(posedge wire_rx_clk or negedge rst_n) begin
                if (!rst_n) begin
                    rx_rst_s1 <= 1'b0;
                    rx_rst_s2 <= 1'b0;
                end else begin
                    rx_rst_s1 <= 1'b1;
                    rx_rst_s2 <= rx_rst_s1;
                end
            end

            assign fifo_wr_clk   = wire_rx_clk;
            assign fifo_wr_rst_n = rx_rst_s2;

            logic [51:0] rx_shift;
            logic [7:0]  rx_crc_calc;
            logic [5:0]  rx_crc_in;
            logic [5:0]  rx_beat_cnt;
            logic        rx_frame_overlong;

            always_ff @(posedge wire_rx_clk or negedge rx_rst_s2) begin
                if (!rx_rst_s2) begin
                    rx_shift          <= '0;
                    rx_crc_calc       <= 8'h00;
                    rx_crc_in         <= 6'h00;
                    rx_beat_cnt       <= 6'd0;
                    rx_frame_overlong <= 1'b0;
                    fifo_wr_en        <= 1'b0;
                    fifo_wr_data      <= '0;
                    crc_err_tog_rx    <= 1'b0;
                    frame_err_tog_rx  <= 1'b0;
                end else begin
                    fifo_wr_en <= 1'b0;

                    if (wire_rx_frame) begin
                        if (rx_beat_cnt == 6'd0) begin
                            // Beat 0: initialize payload & CRC accumulators
                            rx_shift          <= {50'd0, wire_rx_data};
                            rx_crc_calc       <= crc8_step2(8'h00, wire_rx_data);
                            rx_crc_in         <= 6'h00;
                            rx_beat_cnt       <= 6'd1;
                            rx_frame_overlong <= 1'b0;
                        end else if (rx_beat_cnt < 6'd26) begin
                            // Beats 1..25: payload + seq
                            rx_shift    <= {rx_shift[49:0], wire_rx_data};
                            rx_crc_calc <= crc8_step2(rx_crc_calc, wire_rx_data);
                            rx_beat_cnt <= rx_beat_cnt + 6'd1;
                        end else if (rx_beat_cnt < 6'd29) begin
                            // Beats 26..28: first 6 bits of CRC
                            rx_crc_in   <= {rx_crc_in[3:0], wire_rx_data};
                            rx_beat_cnt <= rx_beat_cnt + 6'd1;
                        end else if (rx_beat_cnt == 6'd29) begin
                            // Beat 29: final 2 bits of CRC -> validate frame!
                            logic [7:0] full_rx_crc;
                            full_rx_crc = {rx_crc_in, wire_rx_data};
                            if (full_rx_crc == rx_crc_calc) begin
                                fifo_wr_en   <= 1'b1;
                                fifo_wr_data <= rx_shift;
                            end else begin
                                crc_err_tog_rx <= ~crc_err_tog_rx;
                            end
                            rx_beat_cnt <= 6'd30;
                        end else begin
                            // Frame stayed high past 30 beats -> framing error
                            if (!rx_frame_overlong) begin
                                frame_err_tog_rx  <= ~frame_err_tog_rx;
                                rx_frame_overlong <= 1'b1;
                            end
                        end
                    end else begin
                        // Idle between frames: check for truncated frame
                        if ((rx_beat_cnt != 6'd0) && (rx_beat_cnt != 6'd30) && !rx_frame_overlong) begin
                            frame_err_tog_rx <= ~frame_err_tog_rx;
                        end
                        rx_beat_cnt       <= 6'd0;
                        rx_frame_overlong <= 1'b0;
                    end
                end
            end
        end else begin : gen_rx_oversample
            // 100 MHz oversampling path for non-GC mikroBUS/PMOD pins (<= 16 MHz wire clk)
            (* ASYNC_REG = "TRUE" *) logic       rclk_s1, rclk_s2, rclk_prev;
            (* ASYNC_REG = "TRUE" *) logic       rfrm_s1, rfrm_s2;
            (* ASYNC_REG = "TRUE" *) logic [1:0] rdat_s1, rdat_s2;

            assign fifo_wr_clk   = clk;
            assign fifo_wr_rst_n = rst_n;

            logic [51:0] rx_shift;
            logic [7:0]  rx_crc_calc;
            logic [5:0]  rx_crc_in;
            logic [5:0]  rx_beat_cnt;
            logic        rx_frame_overlong;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    rclk_s1           <= 1'b0;
                    rclk_s2           <= 1'b0;
                    rclk_prev         <= 1'b0;
                    rfrm_s1           <= 1'b0;
                    rfrm_s2           <= 1'b0;
                    rdat_s1           <= 2'b00;
                    rdat_s2           <= 2'b00;
                    rx_shift          <= '0;
                    rx_crc_calc       <= 8'h00;
                    rx_crc_in         <= 6'h00;
                    rx_beat_cnt       <= 6'd0;
                    rx_frame_overlong <= 1'b0;
                    fifo_wr_en        <= 1'b0;
                    fifo_wr_data      <= '0;
                    crc_err_tog_rx    <= 1'b0;
                    frame_err_tog_rx  <= 1'b0;
                end else begin
                    rclk_s1   <= wire_rx_clk;
                    rclk_s2   <= rclk_s1;
                    rclk_prev <= rclk_s2;
                    rfrm_s1   <= wire_rx_frame;
                    rfrm_s2   <= rfrm_s1;
                    rdat_s1   <= wire_rx_data;
                    rdat_s2   <= rdat_s1;

                    fifo_wr_en <= 1'b0;

                    if (rclk_s2 && !rclk_prev) begin
                        if (rfrm_s2) begin
                            if (rx_beat_cnt == 6'd0) begin
                                rx_shift          <= {50'd0, rdat_s2};
                                rx_crc_calc       <= crc8_step2(8'h00, rdat_s2);
                                rx_crc_in         <= 6'h00;
                                rx_beat_cnt       <= 6'd1;
                                rx_frame_overlong <= 1'b0;
                            end else if (rx_beat_cnt < 6'd26) begin
                                rx_shift    <= {rx_shift[49:0], rdat_s2};
                                rx_crc_calc <= crc8_step2(rx_crc_calc, rdat_s2);
                                rx_beat_cnt <= rx_beat_cnt + 6'd1;
                            end else if (rx_beat_cnt < 6'd29) begin
                                rx_crc_in   <= {rx_crc_in[3:0], rdat_s2};
                                rx_beat_cnt <= rx_beat_cnt + 6'd1;
                            end else if (rx_beat_cnt == 6'd29) begin
                                logic [7:0] full_rx_crc;
                                full_rx_crc = {rx_crc_in, rdat_s2};
                                if (full_rx_crc == rx_crc_calc) begin
                                    fifo_wr_en   <= 1'b1;
                                    fifo_wr_data <= rx_shift;
                                end else begin
                                    crc_err_tog_rx <= ~crc_err_tog_rx;
                                end
                                rx_beat_cnt <= 6'd30;
                            end else if (!rx_frame_overlong) begin
                                frame_err_tog_rx  <= ~frame_err_tog_rx;
                                rx_frame_overlong <= 1'b1;
                            end
                        end else begin
                            if ((rx_beat_cnt != 6'd0) && (rx_beat_cnt != 6'd30) && !rx_frame_overlong) begin
                                frame_err_tog_rx <= ~frame_err_tog_rx;
                            end
                            rx_beat_cnt       <= 6'd0;
                            rx_frame_overlong <= 1'b0;
                        end
                    end
                end
            end
        end
    endgenerate

    // Elastic dual-clock FIFO
    logic        fifo_rd_en;
    logic [51:0] fifo_rd_data;
    logic        fifo_rd_empty;

    sv_async_fifo #(
        .DATA_W (52),
        .ADDR_W (FIFO_ADDR_W)
    ) u_rx_elastic_fifo (
        .wr_clk     (fifo_wr_clk),
        .wr_rst_n   (fifo_wr_rst_n),
        .wr_en      (fifo_wr_en),
        .wr_data    (fifo_wr_data),
        .wr_full    (fifo_wr_full),
        .wr_ovf_tog (fifo_wr_ovf_tog),
        .rd_clk     (clk),
        .rd_rst_n   (rst_n),
        .rd_en      (fifo_rd_en),
        .rd_data    (fifo_rd_data),
        .rd_empty   (fifo_rd_empty),
        .rd_level   (rx_fifo_level)
    );

    logic unused_full;
    assign unused_full = fifo_wr_full;

    // ========================================================================
    // 3. LOCAL ELASTIC CONSUMER + CDC ERROR TELEMETRY COUNTERS
    // ========================================================================
    (* ASYNC_REG = "TRUE" *) logic crc_tog_s1,   crc_tog_s2,   crc_tog_prev;
    (* ASYNC_REG = "TRUE" *) logic frm_tog_s1,   frm_tog_s2,   frm_tog_prev;
    (* ASYNC_REG = "TRUE" *) logic ovf_tog_s1,   ovf_tog_s2,   ovf_tog_prev;

    localparam logic [FIFO_ADDR_W:0] FIFO_DEPTH_U = (FIFO_ADDR_W+1)'(1 << FIFO_ADDR_W);
    logic [FIFO_ADDR_W:0] eff_watermark;
    assign eff_watermark = (prefill_watermark == '0)          ? ((FIFO_ADDR_W+1)'(1 << (FIFO_ADDR_W - 1))) :
                           (prefill_watermark > FIFO_DEPTH_U) ? FIFO_DEPTH_U :
                                                                prefill_watermark;

    logic       have_first_seq;
    logic [3:0] expected_seq;

    // Combinational read enable for FWFT elastic FIFO
    always_comb begin
        if (!async_free_run_en) begin
            fifo_rd_en = !fifo_rd_empty;
        end else begin
            fifo_rd_en = elastic_locked && rx_consume_en && !fifo_rd_empty;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            crc_tog_s1     <= 1'b0;
            crc_tog_s2     <= 1'b0;
            crc_tog_prev   <= 1'b0;
            frm_tog_s1     <= 1'b0;
            frm_tog_s2     <= 1'b0;
            frm_tog_prev   <= 1'b0;
            ovf_tog_s1     <= 1'b0;
            ovf_tog_s2     <= 1'b0;
            ovf_tog_prev   <= 1'b0;
            rx_valid       <= 1'b0;
            rx_held        <= 1'b0;
            rx_ch0         <= '0;
            rx_ch1         <= '0;
            rx_seq         <= 4'd0;
            elastic_locked <= 1'b0;
            have_first_seq <= 1'b0;
            expected_seq   <= 4'd0;
            rx_ok_cnt      <= 32'd0;
            crc_err_cnt    <= 32'd0;
            frame_err_cnt  <= 32'd0;
            seq_gap_cnt    <= 32'd0;
            rx_ovf_cnt     <= 32'd0;
            rx_udf_cnt     <= 32'd0;
        end else begin
            // CDC toggle synchronizers for remote-clock error events
            crc_tog_s1   <= crc_err_tog_rx;
            crc_tog_s2   <= crc_tog_s1;
            crc_tog_prev <= crc_tog_s2;

            frm_tog_s1   <= frame_err_tog_rx;
            frm_tog_s2   <= frm_tog_s1;
            frm_tog_prev <= frm_tog_s2;

            ovf_tog_s1   <= fifo_wr_ovf_tog;
            ovf_tog_s2   <= ovf_tog_s1;
            ovf_tog_prev <= ovf_tog_s2;

            if (clear_stats) begin
                rx_ok_cnt     <= 32'd0;
                crc_err_cnt   <= 32'd0;
                frame_err_cnt <= 32'd0;
                seq_gap_cnt   <= 32'd0;
                rx_ovf_cnt    <= 32'd0;
                rx_udf_cnt    <= 32'd0;
            end else begin
                if (crc_tog_s2 != crc_tog_prev) crc_err_cnt   <= crc_err_cnt + 32'd1;
                if (frm_tog_s2 != frm_tog_prev) frame_err_cnt <= frame_err_cnt + 32'd1;
                if (ovf_tog_s2 != ovf_tog_prev) rx_ovf_cnt    <= rx_ovf_cnt + 32'd1;
            end

            // Elastic watermark lock logic
            if (!async_free_run_en) begin
                elastic_locked <= 1'b0;
            end else if (!elastic_locked && (rx_fifo_level >= eff_watermark)) begin
                elastic_locked <= 1'b1;
            end

            // Default outputs
            rx_valid <= 1'b0;
            rx_held  <= 1'b0;

            if (fifo_rd_en) begin
                logic [3:0] popped_seq;
                popped_seq     = fifo_rd_data[3:0];
                rx_ch0         <= signed'(fifo_rd_data[51:28]);
                rx_ch1         <= signed'(fifo_rd_data[27:4]);
                rx_seq         <= popped_seq;
                rx_valid       <= 1'b1;
                rx_held        <= 1'b0;
                if (!clear_stats) begin
                    rx_ok_cnt <= rx_ok_cnt + 32'd1;
                    if (have_first_seq && (popped_seq != expected_seq)) begin
                        seq_gap_cnt <= seq_gap_cnt + 32'd1;
                    end
                end
                have_first_seq <= 1'b1;
                expected_seq   <= popped_seq + 4'd1;
            end else if (async_free_run_en && elastic_locked && rx_consume_en && fifo_rd_empty) begin
                // Elastic underflow -> Zero-Order Hold last valid rx_ch0/rx_ch1
                rx_valid <= 1'b1;
                rx_held  <= 1'b1;
                if (!clear_stats) begin
                    rx_udf_cnt <= rx_udf_cnt + 32'd1;
                end
            end
        end
    end

endmodule
