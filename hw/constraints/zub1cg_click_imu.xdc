# ============================================================================
# Avnet ZUBoard 1CG — Level 3 MikroE Click (mikroBUS) 6-DOF IMU SPI Constraints
#
# Verified directly from hw/board_files/zub1cg/1.0/part0_pins.xml & board.xml.
# IMPORTANT: All HD_CLICK_*_1V8 signals reside on a 1.8 V HD I/O bank and pass
# through the ZUBoard's onboard 1.8 V <-> 3.3 V bidirectional level translators
# to the physical mikroBUS Click socket. ALWAYS keep IOSTANDARD LVCMOS18.
# ============================================================================

# Primary SPI Master Interface (MikroE 6DOF IMU 14 Click / ICM-42688-P)
set_property PACKAGE_PIN F6  [get_ports {click_spi_sck_o}]
set_property PACKAGE_PIN E5  [get_ports {click_spi_mosi_o}]
set_property PACKAGE_PIN E6  [get_ports {click_spi_miso_i}]
set_property PACKAGE_PIN G7  [get_ports {click_spi_cs_n_o}]

# Hardware Data-Ready Interrupt (DRDY) & Active-Low Reset
set_property PACKAGE_PIN E8  [get_ports {click_imu_drdy_i}]
set_property PACKAGE_PIN D8  [get_ports {click_imu_rst_n_o}]

set_property IOSTANDARD LVCMOS18 [get_ports {click_spi_sck_o}]
set_property IOSTANDARD LVCMOS18 [get_ports {click_spi_mosi_o}]
set_property IOSTANDARD LVCMOS18 [get_ports {click_spi_miso_i}]
set_property IOSTANDARD LVCMOS18 [get_ports {click_spi_cs_n_o}]
set_property IOSTANDARD LVCMOS18 [get_ports {click_imu_drdy_i}]
set_property IOSTANDARD LVCMOS18 [get_ports {click_imu_rst_n_o}]

# Optional Secondary Click Pins (uncomment when wired in Block Design):
# set_property PACKAGE_PIN G5  [get_ports {click_spi_cs1_an_o}]   ;# HD_CLICK_CS1_AN_1V8
# set_property PACKAGE_PIN G6  [get_ports {click_imu_fsync_o}]    ;# HD_CLICK_PWM_1V8
# set_property PACKAGE_PIN F8  [get_ports {click_i2c_scl_io}]     ;# HD_CLICK_SCL_1V8
# set_property PACKAGE_PIN F7  [get_ports {click_i2c_sda_io}]     ;# HD_CLICK_SDA_1V8
# set_property PACKAGE_PIN D6  [get_ports {click_uart_tx_o}]      ;# HD_CLICK_TX_1V8
# set_property PACKAGE_PIN D7  [get_ports {click_uart_rx_i}]      ;# HD_CLICK_RX_1V8

# Asynchronous external DRDY input (2-FF synchronized inside sv_imu_spi_master)
set_false_path -from [get_ports {click_imu_drdy_i}]
