// ============================================================================
// Module: imu_spi_bd_wrap
// Description:
//   Thin Verilog-2001 wrapper around sv_imu_spi_master.sv for Vivado 2024.2
//   IP Integrator (`create_bd_cell -type module -reference imu_spi_bd_wrap`).
//   Maps to canonical PL AXI4-Lite slot ZUB1CG_SLOT_IMU_SPI_BASE (0x8004_0000)
//   and exposes the 6 MikroE Click (mikroBUS) 1.8 V HD-bank I/O pins.
// ============================================================================
`timescale 1ns / 1ps

module imu_spi_bd_wrap (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi, ASSOCIATED_RESET aresetn" *)
    input  wire        aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        aresetn,

    // AXI4-Lite Slave (64-byte address space @ 0x8004_0000)
    input  wire [5:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [5:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    // Hardware Interrupt to PS GIC (1-cycle rising pulse on burst completion)
    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq_drdy_done_o INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY EDGE_RISING" *)
    output wire        irq_drdy_done_o,

    // External MikroE Click SPI + DRDY + RST Pins (LVCMOS18 HD Bank)
    output wire        spi_sck_o,
    output wire        spi_mosi_o,
    input  wire        spi_miso_i,
    output wire        spi_cs_n_o,
    input  wire        imu_drdy_i,
    output wire        imu_rst_n_o
);

    wire [31:0] unused_m_axis_tdata;
    wire        unused_m_axis_tvalid;
    wire        unused_m_axis_tlast;

    sv_imu_spi_master #(
        .VERSION_ID (32'h5A55_0301)
    ) u_imu_spi_master (
        .aclk            (aclk),
        .aresetn         (aresetn),
        .s_axi_awaddr    (s_axi_awaddr),
        .s_axi_awvalid   (s_axi_awvalid),
        .s_axi_awready   (s_axi_awready),
        .s_axi_wdata     (s_axi_wdata),
        .s_axi_wstrb     (s_axi_wstrb),
        .s_axi_wvalid    (s_axi_wvalid),
        .s_axi_wready    (s_axi_wready),
        .s_axi_bresp     (s_axi_bresp),
        .s_axi_bvalid    (s_axi_bvalid),
        .s_axi_bready    (s_axi_bready),
        .s_axi_araddr    (s_axi_araddr),
        .s_axi_arvalid   (s_axi_arvalid),
        .s_axi_arready   (s_axi_arready),
        .s_axi_rdata     (s_axi_rdata),
        .s_axi_rresp     (s_axi_rresp),
        .s_axi_rvalid    (s_axi_rvalid),
        .s_axi_rready    (s_axi_rready),
        .m_axis_tdata    (unused_m_axis_tdata),
        .m_axis_tvalid   (unused_m_axis_tvalid),
        .m_axis_tready   (1'b1),
        .m_axis_tlast    (unused_m_axis_tlast),
        .irq_drdy_done_o (irq_drdy_done_o),
        .spi_sck_o       (spi_sck_o),
        .spi_mosi_o      (spi_mosi_o),
        .spi_miso_i      (spi_miso_i),
        .spi_cs_n_o      (spi_cs_n_o),
        .imu_drdy_i      (imu_drdy_i),
        .imu_rst_n_o     (imu_rst_n_o)
    );

    /* verilator lint_off UNUSEDSIGNAL */
    wire _unused_ok = &{1'b0, unused_m_axis_tdata, unused_m_axis_tvalid, unused_m_axis_tlast};
    /* verilator lint_on UNUSEDSIGNAL */

endmodule
