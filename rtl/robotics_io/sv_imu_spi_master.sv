// ============================================================================
// Module: sv_imu_spi_master
// Description:
//   ZUBoard 1CG Stage 3 (Level 3) Hardware-Timestamped 6-DOF IMU SPI Master
//   targeting MikroE 6DOF IMU 14 Click (TDK ICM-42688-P) & IMU 11 Click (LSM6DSO)
//   over the onboard mikroBUS Click socket (LVCMOS18 HD Bank pins).
//
// Key Features:
//   - Sub-10 ns 64-bit hardware timestamp latched on 2-FF-synchronized DRDY edge
//   - Programmable SPI Mode 0 (CPOL=0,CPHA=0) & Mode 3 (CPOL=1,CPHA=1) + clk_div
//   - Manual 16-bit (addr + data) SPI register read/write for WHO_AM_I & init
//   - Autonomous DRDY-triggered 15-byte burst read (1 cmd byte + 14 data bytes:
//     Temp + Accel XYZ + Gyro XYZ) with configurable big/little-endian packing
//   - Zero-tear atomic read-snapshot: reading 0x10 (TS_LO) freezes all 6 sample
//     words (0x10..0x24) so Cortex-R5F never sees a torn timestamp or IMU frame
//   - Optional 6-word AXI4-Stream Master output (tlast on word 5) + irq pulse
//
// AXI4-Lite Register Map (64-byte space, 32-bit aligned):
//   0x00 RW CTRL    : [0] en, [1] auto_burst_en, [2] cpol, [3] cpha,
//                     [4] sw_burst_trig (WO pulse), [5] little_endian,
//                     [6] imu_rst_n_o (active-low reset to Click RST pin),
//                     [15:8] clk_div (SCLK = aclk / (2*(clk_div+1))),
//                     [23:16] burst_cmd_byte (default 0x9D for ICM-42688-P)
//   0x04 RW TX_CMD  : [15:8] reg_addr_cmd, [7:0] tx_data; writing starts manual xfer
//   0x08 RO RX_DATA : [7:0] last manual SPI RX byte, [15:8] echo of cmd byte
//   0x0C RO STATUS  : [0] busy, [1] manual_done, [2] burst_valid,
//                     [3] drdy_sync_level, [4] axis_ovf, [31:16] sample_seq[15:0]
//   0x10 RO TS_LO   : Latches atomic snapshot of 0x10..0x24 on read; returns ts[31:0]
//   0x14 RO TS_HI   : Snapshot ts[63:32]
//   0x18 RO TEMP_AX : Snapshot {temp_i16[15:0], ax_i16[15:0]}
//   0x1C RO AY_AZ   : Snapshot {ay_i16[15:0],   az_i16[15:0]}
//   0x20 RO GX_GY   : Snapshot {gx_i16[15:0],   gy_i16[15:0]}
//   0x24 RO GZ_SEQ  : Snapshot {gz_i16[15:0],   sample_seq[15:0]}
//   0x3C RO VERSION : 32'h5A55_0301
// ============================================================================
`timescale 1ns / 1ps

module sv_imu_spi_master #(
    parameter logic [31:0] VERSION_ID = 32'h5A55_0301
) (
    input  logic        aclk,
    input  logic        aresetn,

    // AXI4-Lite Slave (64-byte address space)
    input  logic [5:0]  s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,
    input  logic [5:0]  s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,

    // AXI4-Stream Master (6-word IMU packet on each completed DRDY burst)
    output logic [31:0] m_axis_tdata,
    output logic        m_axis_tvalid,
    input  logic        m_axis_tready,
    output logic        m_axis_tlast,

    // Hardware Interrupt to Cortex-R5F GIC (1-cycle pulse on burst completion)
    output logic        irq_drdy_done_o,

    // External MikroE Click SPI + DRDY + RST Pins (LVCMOS18 via level translator)
    output logic        spi_sck_o,
    output logic        spi_mosi_o,
    input  logic        spi_miso_i,
    output logic        spi_cs_n_o,
    input  logic        imu_drdy_i,
    output logic        imu_rst_n_o
);

    // ------------------------------------------------------------------------
    // 1. Free-Running 64-Bit Hardware Timestamp & 2-FF DRDY Edge Synchronizer
    // ------------------------------------------------------------------------
    logic [63:0] ts_counter;
    logic [2:0]  drdy_sync;
    logic        drdy_rise;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            ts_counter <= 64'd0;
            drdy_sync  <= 3'b000;
        end else begin
            ts_counter <= ts_counter + 64'd1;
            drdy_sync  <= {drdy_sync[1:0], imu_drdy_i};
        end
    end

    assign drdy_rise = drdy_sync[1] && !drdy_sync[2];

    // ------------------------------------------------------------------------
    // 2. Control & Configuration Registers
    // ------------------------------------------------------------------------
    logic        ctrl_en;
    logic        ctrl_auto_burst;
    logic        ctrl_cpol;
    logic        ctrl_cpha;
    logic        ctrl_le;
    logic        ctrl_imu_rst_n;
    logic [7:0]  ctrl_clk_div;
    logic [7:0]  ctrl_burst_cmd;

    logic        sw_burst_pulse;
    logic        manual_start_pulse;
    logic [15:0] manual_tx_cmd;
    logic [15:0] manual_rx_data;
    logic        manual_done;
    logic        burst_valid;
    logic        axis_ovf;
    logic [15:0] sample_seq;

    assign imu_rst_n_o = ctrl_imu_rst_n;

    // Latest completed burst sample (live double-buffered source)
    logic [31:0] live_words [0:5];
    // Frozen read-snapshot latched atomically when CPU reads 0x10 (TS_LO)
    logic [31:0] snap_words [0:5];

    // ------------------------------------------------------------------------
    // 3. SPI Master FSM (Supports Mode 0 & Mode 3, Manual 2B & Burst 15B)
    // ------------------------------------------------------------------------
    typedef enum logic [2:0] {
        SPI_IDLE      = 3'd0,
        SPI_CS_SETUP  = 3'd1,
        SPI_SHIFT     = 3'd2,
        SPI_CS_HOLD   = 3'd3,
        SPI_COMMIT    = 3'd4
    } spi_state_t;

    spi_state_t  spi_state;
    logic        spi_is_burst;
    logic [7:0]  clk_cnt;
    logic        sck_int;
    logic        half_phase;      // 0 = leading edge next, 1 = trailing edge next
    logic [3:0]  byte_idx;        // 0..1 (manual) or 0..14 (burst)
    logic [3:0]  total_bytes;     // 2 or 15
    logic [2:0]  bit_idx;         // 7 down to 0
    logic        cpha1_shift_pend;// For CPHA=1: defer MOSI shift from trailing edge to next leading edge
    logic [7:0]  tx_shift;
    logic [7:0]  rx_shift;
    logic [7:0]  rx_buf [0:13];   // 14 payload bytes for burst read
    logic [63:0] ts_burst_latched;
    logic        drdy_pend;       // Latch pending DRDY edge if SPI briefly busy
    logic [63:0] ts_pend;

    logic [7:0]  rx_byte_complete;
    assign rx_byte_complete = {rx_shift[6:0], spi_miso_i};

    // Helper: pack 2 bytes into signed 16-bit word honoring big/little-endian mode
    function automatic logic [15:0] pack_i16(
        input logic       le,
        input logic [7:0] b0,
        input logic [7:0] b1
    );
        pack_i16 = le ? {b1, b0} : {b0, b1};
    endfunction

    logic [15:0] w_temp, w_ax, w_ay, w_az, w_gx, w_gy, w_gz;
    assign w_temp = pack_i16(ctrl_le, rx_buf[0],  rx_buf[1]);
    assign w_ax   = pack_i16(ctrl_le, rx_buf[2],  rx_buf[3]);
    assign w_ay   = pack_i16(ctrl_le, rx_buf[4],  rx_buf[5]);
    assign w_az   = pack_i16(ctrl_le, rx_buf[6],  rx_buf[7]);
    assign w_gx   = pack_i16(ctrl_le, rx_buf[8],  rx_buf[9]);
    assign w_gy   = pack_i16(ctrl_le, rx_buf[10], rx_buf[11]);
    assign w_gz   = pack_i16(ctrl_le, rx_buf[12], rx_buf[13]);

    // AXI4-Stream 6-word packetizer state
    logic        axis_active;
    logic [2:0]  axis_idx;
    logic [31:0] axis_words [0:5];

    assign m_axis_tvalid = axis_active;
    assign m_axis_tdata  = axis_words[axis_idx];
    assign m_axis_tlast  = axis_active && (axis_idx == 3'd5);

    logic spi_busy;
    assign spi_busy = (spi_state != SPI_IDLE);

    // Drive physical SPI outputs
    assign spi_sck_o  = (spi_state == SPI_SHIFT) ? sck_int : ctrl_cpol;
    assign spi_cs_n_o = (spi_state == SPI_IDLE || spi_state == SPI_COMMIT);
    assign spi_mosi_o = tx_shift[7];

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            spi_state        <= SPI_IDLE;
            spi_is_burst     <= 1'b0;
            clk_cnt          <= 8'd0;
            sck_int          <= 1'b0;
            half_phase       <= 1'b0;
            byte_idx         <= 4'd0;
            total_bytes      <= 4'd0;
            bit_idx          <= 3'd7;
            cpha1_shift_pend <= 1'b0;
            tx_shift         <= 8'h00;
            rx_shift         <= 8'h00;
            ts_burst_latched <= 64'd0;
            drdy_pend        <= 1'b0;
            ts_pend          <= 64'd0;
            manual_rx_data   <= 16'h0000;
            manual_done      <= 1'b0;
            burst_valid      <= 1'b0;
            sample_seq       <= 16'd0;
            irq_drdy_done_o  <= 1'b0;
            axis_active      <= 1'b0;
            axis_idx         <= 3'd0;
            axis_ovf         <= 1'b0;
            for (int k = 0; k < 14; k++) rx_buf[k] <= 8'h00;
            for (int k = 0; k < 6; k++) begin
                live_words[k] <= 32'd0;
                axis_words[k] <= 32'd0;
            end
        end else begin
            irq_drdy_done_o <= 1'b0;

            // Capture hardware DRDY edge with exact 1-cycle timestamp even if busy
            if (ctrl_en && ctrl_auto_burst && drdy_rise) begin
                drdy_pend <= 1'b1;
                ts_pend   <= ts_counter;
            end

            // AXI4-Stream handshake progression
            if (axis_active && m_axis_tready) begin
                if (axis_idx == 3'd5) begin
                    axis_active <= 1'b0;
                    axis_idx    <= 3'd0;
                end else begin
                    axis_idx <= axis_idx + 3'd1;
                end
            end

            case (spi_state)
                SPI_IDLE: begin
                    sck_int    <= ctrl_cpol;
                    half_phase <= 1'b0;
                    clk_cnt    <= 8'd0;
                    if (ctrl_en && manual_start_pulse) begin
                        spi_is_burst     <= 1'b0;
                        manual_done      <= 1'b0;
                        total_bytes      <= 4'd2;
                        byte_idx         <= 4'd0;
                        bit_idx          <= 3'd7;
                        cpha1_shift_pend <= 1'b0;
                        tx_shift         <= manual_tx_cmd[15:8];
                        rx_shift         <= 8'h00;
                        spi_state        <= SPI_CS_SETUP;
                    end else if (ctrl_en && (drdy_pend || (ctrl_auto_burst && drdy_rise) || sw_burst_pulse)) begin
                        spi_is_burst     <= 1'b1;
                        drdy_pend        <= 1'b0;
                        ts_burst_latched <= drdy_pend ? ts_pend : ts_counter;
                        total_bytes      <= 4'd15;
                        byte_idx         <= 4'd0;
                        bit_idx          <= 3'd7;
                        cpha1_shift_pend <= 1'b0;
                        tx_shift         <= ctrl_burst_cmd;
                        rx_shift         <= 8'h00;
                        spi_state        <= SPI_CS_SETUP;
                    end
                end

                SPI_CS_SETUP: begin
                    sck_int <= ctrl_cpol;
                    if (clk_cnt >= ctrl_clk_div) begin
                        clk_cnt    <= 8'd0;
                        half_phase <= 1'b0;
                        spi_state  <= SPI_SHIFT;
                    end else begin
                        clk_cnt <= clk_cnt + 8'd1;
                    end
                end

                SPI_SHIFT: begin
                    if (clk_cnt >= ctrl_clk_div) begin
                        clk_cnt <= 8'd0;
                        if (!half_phase) begin
                            // Leading clock edge:
                            //   CPHA=0 -> sample MISO on leading edge
                            //   CPHA=1 -> update MOSI on leading edge (full half-cycle setup & hold!)
                            sck_int    <= !ctrl_cpol;
                            half_phase <= 1'b1;
                            if (!ctrl_cpha) begin
                                rx_shift <= rx_byte_complete;
                            end else if (cpha1_shift_pend) begin
                                cpha1_shift_pend <= 1'b0;
                                if (bit_idx == 3'd7) begin
                                    if (!spi_is_burst && byte_idx == 4'd1) begin
                                        tx_shift <= manual_tx_cmd[7:0];
                                    end else begin
                                        tx_shift <= 8'h00;
                                    end
                                end else begin
                                    tx_shift <= {tx_shift[6:0], 1'b0};
                                end
                            end
                        end else begin
                            // Trailing clock edge:
                            //   CPHA=1 -> sample MISO on trailing edge; defer MOSI shift to next leading edge
                            //   CPHA=0 -> update MOSI on trailing edge
                            sck_int    <= ctrl_cpol;
                            half_phase <= 1'b0;
                            if (ctrl_cpha) begin
                                rx_shift <= rx_byte_complete;
                            end

                            if (bit_idx == 3'd0) begin
                                // Store completed RX byte
                                logic [7:0] done_byte;
                                done_byte = ctrl_cpha ? rx_byte_complete : rx_shift;
                                if (!spi_is_burst) begin
                                    if (byte_idx == 4'd0) manual_rx_data[15:8] <= done_byte;
                                    else                  manual_rx_data[7:0]  <= done_byte;
                                end else if (byte_idx >= 4'd1) begin
                                    rx_buf[byte_idx - 4'd1] <= done_byte;
                                end

                                if (byte_idx + 4'd1 >= total_bytes) begin
                                    spi_state <= SPI_CS_HOLD;
                                end else begin
                                    byte_idx <= byte_idx + 4'd1;
                                    bit_idx  <= 3'd7;
                                    if (ctrl_cpha) begin
                                        cpha1_shift_pend <= 1'b1;
                                    end else if (!spi_is_burst && byte_idx == 4'd0) begin
                                        tx_shift <= manual_tx_cmd[7:0];
                                    end else begin
                                        tx_shift <= 8'h00;
                                    end
                                end
                            end else begin
                                bit_idx <= bit_idx - 3'd1;
                                if (ctrl_cpha) begin
                                    cpha1_shift_pend <= 1'b1;
                                end else begin
                                    tx_shift <= {tx_shift[6:0], 1'b0};
                                end
                            end
                        end
                    end else begin
                        clk_cnt <= clk_cnt + 8'd1;
                    end
                end

                SPI_CS_HOLD: begin
                    sck_int <= ctrl_cpol;
                    if (clk_cnt >= ctrl_clk_div) begin
                        clk_cnt   <= 8'd0;
                        spi_state <= SPI_COMMIT;
                    end else begin
                        clk_cnt <= clk_cnt + 8'd1;
                    end
                end

                SPI_COMMIT: begin
                    if (!spi_is_burst) begin
                        manual_done <= 1'b1;
                    end else begin
                        logic [15:0] next_seq;
                        next_seq = sample_seq + 16'd1;
                        sample_seq      <= next_seq;
                        burst_valid     <= 1'b1;
                        irq_drdy_done_o <= 1'b1;

                        live_words[0] <= ts_burst_latched[31:0];
                        live_words[1] <= ts_burst_latched[63:32];
                        live_words[2] <= {w_temp, w_ax};
                        live_words[3] <= {w_ay,   w_az};
                        live_words[4] <= {w_gx,   w_gy};
                        live_words[5] <= {w_gz,   next_seq};

                        if (!axis_active) begin
                            axis_words[0] <= ts_burst_latched[31:0];
                            axis_words[1] <= ts_burst_latched[63:32];
                            axis_words[2] <= {w_temp, w_ax};
                            axis_words[3] <= {w_ay,   w_az};
                            axis_words[4] <= {w_gx,   w_gy};
                            axis_words[5] <= {w_gz,   next_seq};
                            axis_active   <= 1'b1;
                            axis_idx      <= 3'd0;
                        end else begin
                            axis_ovf <= 1'b1;
                        end
                    end
                    spi_state <= SPI_IDLE;
                end

                default: spi_state <= SPI_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // 4. AXI4-Lite Slave via Reusable sv_axil_slave_if + Atomic Snapshot Read
    // ------------------------------------------------------------------------
    logic        bus_wr_en;
    logic [5:0]  bus_wr_addr;
    logic [31:0] bus_wr_data;
    logic [3:0]  bus_wr_strb;
    logic        bus_rd_en;
    logic [5:0]  bus_rd_addr;
    logic [31:0] bus_rd_data;

    sv_axil_slave_if #(
        .ADDR_W  (6),
        .PIPE_WR (1'b0)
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
        .rd_data       (bus_rd_data)
    );

    // Combinational read mux (registered by u_axil_if on bus_rd_en)
    always_comb begin
        unique case (bus_rd_addr[5:2])
            4'h0:    bus_rd_data = {8'h00, ctrl_burst_cmd, ctrl_clk_div, 1'b0,
                                    ctrl_imu_rst_n, ctrl_le, 1'b0, ctrl_cpha,
                                    ctrl_cpol, ctrl_auto_burst, ctrl_en};
            4'h1:    bus_rd_data = {16'h0000, manual_tx_cmd};
            4'h2:    bus_rd_data = {16'h0000, manual_rx_data};
            4'h3:    bus_rd_data = {sample_seq, 11'd0, axis_ovf, drdy_sync[1],
                                    burst_valid, manual_done, spi_busy};
            4'h4:    bus_rd_data = live_words[0]; // 0x10 TS_LO (triggers atomic snapshot)
            4'h5:    bus_rd_data = snap_words[1]; // 0x14 TS_HI
            4'h6:    bus_rd_data = snap_words[2]; // 0x18 TEMP_AX
            4'h7:    bus_rd_data = snap_words[3]; // 0x1C AY_AZ
            4'h8:    bus_rd_data = snap_words[4]; // 0x20 GX_GY
            4'h9:    bus_rd_data = snap_words[5]; // 0x24 GZ_SEQ
            4'hF:    bus_rd_data = VERSION_ID;    // 0x3C VERSION
            default: bus_rd_data = 32'h0000_0000;
        endcase
    end

    wire _unused_ok = &{1'b0, bus_wr_addr[1:0], bus_rd_addr[1:0],
                        bus_wr_strb[3], bus_wr_data[31:24]};

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            ctrl_en            <= 1'b0;
            ctrl_auto_burst    <= 1'b0;
            ctrl_cpol          <= 1'b1;   // Default Mode 3 (ICM-42688-P & LSM6DSO compatible)
            ctrl_cpha          <= 1'b1;
            ctrl_le            <= 1'b0;   // Default Big-Endian (ICM-42688-P)
            ctrl_imu_rst_n     <= 1'b1;
            ctrl_clk_div       <= 8'd9;   // 10 MHz SPI @ 200 MHz aclk
            ctrl_burst_cmd     <= 8'h9D;  // ICM-42688-P TEMP_DATA1 (0x1D | 0x80)
            sw_burst_pulse     <= 1'b0;
            manual_start_pulse <= 1'b0;
            manual_tx_cmd      <= 16'h0000;
            for (int k = 0; k < 6; k++) snap_words[k] <= 32'd0;
        end else begin
            sw_burst_pulse     <= 1'b0;
            manual_start_pulse <= 1'b0;

            if (bus_wr_en) begin
                case (bus_wr_addr[5:2])
                    4'h0: begin // 0x00 CTRL (honors byte strobes)
                        if (bus_wr_strb[0]) begin
                            ctrl_en         <= bus_wr_data[0];
                            ctrl_auto_burst <= bus_wr_data[1];
                            ctrl_cpol       <= bus_wr_data[2];
                            ctrl_cpha       <= bus_wr_data[3];
                            sw_burst_pulse  <= bus_wr_data[4];
                            ctrl_le         <= bus_wr_data[5];
                            ctrl_imu_rst_n  <= bus_wr_data[6];
                        end
                        if (bus_wr_strb[1]) ctrl_clk_div   <= bus_wr_data[15:8];
                        if (bus_wr_strb[2]) ctrl_burst_cmd <= bus_wr_data[23:16];
                    end
                    4'h1: begin // 0x04 TX_CMD (honors byte strobes)
                        if (bus_wr_strb[0]) manual_tx_cmd[7:0]  <= bus_wr_data[7:0];
                        if (bus_wr_strb[1]) manual_tx_cmd[15:8] <= bus_wr_data[15:8];
                        if (bus_wr_strb[0] || bus_wr_strb[1]) manual_start_pulse <= 1'b1;
                    end
                    default: ;
                endcase
            end

            // Atomic snapshot freeze on 0x10 (TS_LO) read
            if (bus_rd_en && (bus_rd_addr[5:2] == 4'h4)) begin
                for (int k = 0; k < 6; k++) snap_words[k] <= live_words[k];
            end
        end
    end

endmodule
