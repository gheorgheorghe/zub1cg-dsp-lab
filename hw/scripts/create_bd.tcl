# ============================================================================
# Vivado 2024.2 Reproducible Block Design Script for Avnet ZUBoard 1CG
# Supports monorepo PROJECT selection:
#   PROJECT=stage0          -> Stage 0 NCO + Loopback Shell        (zub1cg_stage0)
#   PROJECT=stage1_mems     -> Stage 1 48-bit DRG/HRG HIL          (zub1cg_stage1_mems)
#   PROJECT=stage1_mems_imu -> Stage 1 Triad + Level 3 Click IMU   (zub1cg_stage1_mems_imu)
#   PROJECT=stage2_radar    -> Stage 2 Pulse-Doppler Radar         (zub1cg_stage2_radar)
#   PROJECT=stage2_radar_ai -> Stage 2 Radar + (2+1)D Neural TBD   (zub1cg_stage2_radar_ai)
# Optional composable flag:
#   ENABLE_CLICK_IMU=1      -> Co-host sv_imu_spi_master @ 0x8004_0000 on any PROJECT
# ============================================================================
set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize "$script_dir/../.."]
set build_dir  "$repo_root/hw/build"

set project_sel "stage0"
if {[info exists ::env(PROJECT)] && $::env(PROJECT) ne ""} {
    set project_sel $::env(PROJECT)
}

set enable_tbd_ai    0
set enable_click_imu 0
if {[info exists ::env(ENABLE_CLICK_IMU)] && $::env(ENABLE_CLICK_IMU) eq "1"} {
    set enable_click_imu 1
}

if {$project_sel eq "stage0"} {
    set proj_name   "zub1cg_stage0"
    set slot_module "stage0_bd_wrap"
    set rtl_files [list \
        "$repo_root/rtl/common/sv_nco_cordic.sv" \
        "$repo_root/rtl/common/sv_axil_slave_if.sv" \
        "$repo_root/rtl/common/axil_regfile.sv" \
        "$repo_root/rtl/common/stage0_dsp_slot.sv" \
        "$repo_root/rtl/common/stage0_bd_wrap.v" \
    ]
} elseif {$project_sel eq "stage1_mems" || $project_sel eq "stage1_mems_imu"} {
    if {$project_sel eq "stage1_mems_imu"} {
        set proj_name        "zub1cg_stage1_mems_imu"
        set enable_click_imu 1
    } else {
        set proj_name        "zub1cg_stage1_mems"
    }
    set slot_module "stage1_bd_wrap"
    set rtl_files [list \
        "$repo_root/rtl/common/sv_axil_slave_if.sv" \
        "$repo_root/rtl/common/sv_nco_cordic.sv" \
        "$repo_root/rtl/common/sv_lockin.sv" \
        "$repo_root/rtl/common/sv_pi_ctrl.sv" \
        "$repo_root/rtl/mems_hil/mems_plant_2dof.sv" \
        "$repo_root/rtl/mems_hil/mems_ctrl_top.sv" \
        "$repo_root/rtl/mems_hil/mems_hil_top.sv" \
        "$repo_root/rtl/mems_hil/mems_tcn_hyst_int8.sv" \
        "$repo_root/rtl/mems_hil/mems_hil_axis_wrap.sv" \
        "$repo_root/rtl/mems_hil/stage1_bd_wrap.v" \
    ]
} elseif {$project_sel eq "stage2_radar" || $project_sel eq "stage2_radar_ai"} {
    if {$project_sel eq "stage2_radar_ai"} {
        set proj_name     "zub1cg_stage2_radar_ai"
        set enable_tbd_ai 1
    } else {
        set proj_name     "zub1cg_stage2_radar"
    }
    set slot_module "stage2_bd_wrap"
    set rtl_files [list \
        "$repo_root/rtl/common/sv_axil_slave_if.sv" \
        "$repo_root/rtl/common/sv_sync_fifo.sv" \
        "$repo_root/rtl/radar_rf/sv_fft_radix2.sv" \
        "$repo_root/rtl/radar_rf/sv_bram_corner_turn.sv" \
        "$repo_root/rtl/radar_rf/sv_ca_cfar_2d.sv" \
        "$repo_root/rtl/radar_rf/sv_radar_rdm_cfar_top.sv" \
        "$repo_root/rtl/radar_rf/sv_radar_echo_gen.sv" \
        "$repo_root/rtl/radar_rf/radar_rf_axis_wrap.sv" \
        "$repo_root/rtl/radar_rf/stage2_bd_wrap.v" \
    ]
} else {
    error "Unknown PROJECT='$project_sel'. Valid options: stage0, stage1_mems, stage1_mems_imu, stage2_radar, stage2_radar_ai"
}

if {$enable_click_imu} {
    lappend rtl_files \
        "$repo_root/rtl/robotics_io/sv_imu_spi_master.sv" \
        "$repo_root/rtl/robotics_io/imu_spi_bd_wrap.v"
}

puts "INFO: Building ZUBoard 1CG Block Design for PROJECT=$project_sel ($proj_name)"

# Locate Avnet ZUBoard 1CG board files automatically (BOARD_REPO, local hw/board_files, or XHub)
set repo_paths {}
if {[info exists ::env(BOARD_REPO)] && $::env(BOARD_REPO) ne ""} {
    lappend repo_paths $::env(BOARD_REPO)
}
if {[file isdirectory "$repo_root/hw/board_files"]} {
    lappend repo_paths "$repo_root/hw/board_files"
}
if {[llength $repo_paths] > 0} {
    set_param board.repoPaths $repo_paths
}

file mkdir $build_dir
create_project -force $proj_name "$build_dir/$proj_name" -part xczu1cg-sbva484-1-e

# Attach Avnet ZUBoard 1CG board part (required for LPDDR4, GbE GEM3, UART1, SD presets)
# Note: Avnet's board.xml uses name="ZUBoard_1CG" (VLNV avnet.com:zuboard_1cg:part0:1.0).
set zub_boards [lsort -unique [concat \
    [get_board_parts -quiet *zuboard_1cg*] \
    [get_board_parts -quiet *ZUBoard_1CG*] \
    [get_board_parts -quiet *zub1cg*]]]
if {[llength $zub_boards] > 0} {
    set board_part [lindex $zub_boards 0]
    puts "INFO: Selecting board part: $board_part"
    set_property board_part $board_part [current_project]
} else {
    puts "WARNING: Avnet ZUBoard 1CG board files not found! Run 'make board-files' or install via Vivado Store."
    if {![info exists ::env(ALLOW_NO_BOARD)]} {
        error "Aborting because ZUBoard 1CG PS presets (LPDDR4/GbE/UART) require board files. Run 'make board-files' first (or set ALLOW_NO_BOARD=1)."
    }
}

# Add RTL sources & constraints
add_files -norecurse $rtl_files
add_files -fileset constrs_1 -norecurse "$repo_root/hw/constraints/zub1cg_base.xdc"
if {$enable_click_imu} {
    add_files -fileset constrs_1 -norecurse "$repo_root/hw/constraints/zub1cg_click_imu.xdc"
}
update_compile_order -fileset sources_1

# Attach Vitis HLS (2+1)D Neural TBD IP catalog repository for stage2_radar_ai
if {$enable_tbd_ai} {
    set hls_ip_repo ""
    if {[info exists ::env(HLS_IP_REPO)] && $::env(HLS_IP_REPO) ne ""} {
        set hls_ip_repo $::env(HLS_IP_REPO)
    } else {
        foreach cand [list \
            "$repo_root/hw/build/hls_ip_tbd_2p1d" \
            "/gemini/gpu-dsp-ml-lab/out/zu1cg_tbd_2p1d/prj_zu1cg_tbd_2p1d_u16/sol_xczu1cg_u16/impl/ip" \
        ] {
            if {[file exists "$cand/component.xml"]} {
                set hls_ip_repo $cand
                break
            }
        }
    }
    if {$hls_ip_repo eq "" || ![file exists "$hls_ip_repo/component.xml"]} {
        error "HLS IP repo for zu1cg_tbd_2p1d not found! Set HLS_IP_REPO or export impl/ip first."
    }
    puts "INFO: Attaching Vitis HLS Neural TBD IP repo: $hls_ip_repo"
    set_property ip_repo_paths [list $hls_ip_repo] [current_project]
    update_ip_catalog
}

# Create Block Design
create_bd_design "zub1cg_bd"

# 1. Zynq UltraScale+ MPSoC Processing System
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ps
if {[llength $zub_boards] > 0} {
    apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
        -config {apply_board_preset "1"} [get_bd_cells zynq_ps]
}

# Configure PS8 pl_clk0 = 100 MHz (preserving Avnet board preset IOPLL/GbE/LPDDR4),
# and synthesize exact PL clocks via MMCM (clk_wiz_pl):
#   stage1_mems / stage1_mems_imu -> 270.000 MHz (Tier 3 FTRT overlapped II=14 -> 19.29 MHz/axis, 154.3x RT @ 125 kHz!)
#   stage2_radar                  -> 200.000 MHz
#   stage2_radar_ai               -> 150.000 MHz (post-route WNS +1.377 ns, Fmax ~189 MHz)
set pl_clk_mhz 100
if {$project_sel eq "stage1_mems" || $project_sel eq "stage1_mems_imu"} {
    set pl_clk_mhz 270
} elseif {$project_sel eq "stage2_radar"} {
    set pl_clk_mhz 200
} elseif {$project_sel eq "stage2_radar_ai"} {
    set pl_clk_mhz 150
}
if {[info exists ::env(PL_CLK_MHZ)] && $::env(PL_CLK_MHZ) ne ""} {
    set pl_clk_mhz $::env(PL_CLK_MHZ)
}
puts "INFO: Target PL fabric clock = ${pl_clk_mhz} MHz"

set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {0} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {1} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__USE__IRQ0 {1} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
] [get_bd_cells zynq_ps]

if {$enable_tbd_ai} {
    # Enable dedicated S_AXI_HP1_FPD (64-bit matched to native 64-bit HLS m_axi_GMEM_IO/WS) for Neural TBD IP
    set_property -dict [list \
        CONFIG.PSU__USE__S_AXI_GP3 {1} \
        CONFIG.PSU__SAXIGP3__DATA_WIDTH {64} \
    ] [get_bd_cells zynq_ps]
}

# 2. PL Clocking & Processor System Reset
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_pl_100m
connect_bd_net [get_bd_pins zynq_ps/pl_resetn0] [get_bd_pins rst_pl_100m/ext_reset_in]

if {$pl_clk_mhz != 100} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 clk_wiz_pl
    set_property -dict [list \
        CONFIG.PRIM_SOURCE {Global_buffer} \
        CONFIG.PRIM_IN_FREQ {100.000} \
        CONFIG.CLKOUT1_REQUESTED_OUT_FREQ [format "%.3f" $pl_clk_mhz] \
        CONFIG.USE_RESET {true} \
        CONFIG.RESET_TYPE {ACTIVE_LOW} \
        CONFIG.USE_LOCKED {true} \
    ] [get_bd_cells clk_wiz_pl]
    connect_bd_net [get_bd_pins zynq_ps/pl_clk0]    [get_bd_pins clk_wiz_pl/clk_in1]
    connect_bd_net [get_bd_pins zynq_ps/pl_resetn0] [get_bd_pins clk_wiz_pl/resetn]
    connect_bd_net [get_bd_pins clk_wiz_pl/clk_out1] [get_bd_pins rst_pl_100m/slowest_sync_clk]
    connect_bd_net [get_bd_pins clk_wiz_pl/locked]   [get_bd_pins rst_pl_100m/dcm_locked]
    set pl_clk_src [get_bd_pins clk_wiz_pl/clk_out1]
} else {
    connect_bd_net [get_bd_pins zynq_ps/pl_clk0] [get_bd_pins rst_pl_100m/slowest_sync_clk]
    set pl_clk_src [get_bd_pins zynq_ps/pl_clk0]
}

# 3. AXI-DMA (Simple Register Mode, 32-bit AXI-Stream MM2S & S2MM)
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 axi_dma_0
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_length_width {23} \
    CONFIG.c_m_axi_mm2s_data_width {64} \
    CONFIG.c_m_axis_mm2s_tdata_width {32} \
    CONFIG.c_m_axi_s2mm_data_width {64} \
    CONFIG.c_s_axis_s2mm_tdata_width {32} \
    CONFIG.c_include_mm2s {1} \
    CONFIG.c_include_s2mm {1} \
] [get_bd_cells axi_dma_0]

# 4. Swappable Project DSP Slot (stage0_bd_wrap, stage1_bd_wrap, or stage2_bd_wrap)
create_bd_cell -type module -reference $slot_module dsp_slot_0
if {$slot_module eq "stage1_bd_wrap"} {
    set_property -dict [list CONFIG.TICK_DIV $pl_clk_mhz] [get_bd_cells dsp_slot_0]
}

# 5. Interconnects (SmartConnect for AXI-Lite control and HP0 DDR data)
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_ctrl
set ctrl_num_mi [expr {2 + ($enable_tbd_ai ? 2 : 0) + ($enable_click_imu ? 1 : 0)}]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI $ctrl_num_mi] [get_bd_cells smc_ctrl]

create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_dma
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] [get_bd_cells smc_dma]

# Interrupt concat (MM2S + S2MM [+ TBD AI done] [+ Click IMU DRDY] -> PS IRQ0)
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 xlconcat_irq
set irq_num_ports [expr {2 + ($enable_tbd_ai ? 1 : 0) + ($enable_click_imu ? 1 : 0)}]
set_property -dict [list CONFIG.NUM_PORTS $irq_num_ports] [get_bd_cells xlconcat_irq]

# Clocks & Resets
foreach clk_pin [list \
    zynq_ps/maxihpm0_lpd_aclk \
    zynq_ps/saxihp0_fpd_aclk \
    axi_dma_0/s_axi_lite_aclk \
    axi_dma_0/m_axi_mm2s_aclk \
    axi_dma_0/m_axi_s2mm_aclk \
    dsp_slot_0/aclk \
    smc_ctrl/aclk \
    smc_dma/aclk \
] {
    connect_bd_net $pl_clk_src [get_bd_pins $clk_pin]
}

foreach rst_pin [list \
    axi_dma_0/axi_resetn \
    dsp_slot_0/aresetn \
    smc_ctrl/aresetn \
    smc_dma/aresetn \
] {
    connect_bd_net [get_bd_pins rst_pl_100m/peripheral_aresetn] [get_bd_pins $rst_pin]
}

# AXI-Lite Control Plane
connect_bd_intf_net [get_bd_intf_pins zynq_ps/M_AXI_HPM0_LPD] [get_bd_intf_pins smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M00_AXI] [get_bd_intf_pins axi_dma_0/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M01_AXI] [get_bd_intf_pins dsp_slot_0/s_axi]

# AXI-DMA Data Plane <-> DDR4
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] [get_bd_intf_pins smc_dma/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_S2MM] [get_bd_intf_pins smc_dma/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_dma/M00_AXI]      [get_bd_intf_pins zynq_ps/S_AXI_HP0_FPD]

# AXI4-Stream Pipeline
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins dsp_slot_0/s_axis]
connect_bd_intf_net [get_bd_intf_pins dsp_slot_0/m_axis]     [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]

# Interrupts
connect_bd_net [get_bd_pins axi_dma_0/mm2s_introut] [get_bd_pins xlconcat_irq/In0]
connect_bd_net [get_bd_pins axi_dma_0/s2mm_introut] [get_bd_pins xlconcat_irq/In1]
connect_bd_net [get_bd_pins xlconcat_irq/dout]      [get_bd_pins zynq_ps/pl_ps_irq0]

# 6. Optional Co-Hosted Vitis HLS INT8 (2+1)D Neural Radar Track-Before-Detect IP (stage2_radar_ai)
if {$enable_tbd_ai} {
    create_bd_cell -type ip -vlnv zub1cg_lab:radar_tbd:tbd_2p1d_infer_q10_hls:1.0 tbd_2p1d_0
    create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_tbd
    set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] [get_bd_cells smc_tbd]

    foreach clk_pin [list \
        zynq_ps/saxihp1_fpd_aclk \
        tbd_2p1d_0/ap_clk \
        smc_tbd/aclk \
    ] {
        connect_bd_net $pl_clk_src [get_bd_pins $clk_pin]
    }
    foreach rst_pin [list \
        tbd_2p1d_0/ap_rst_n \
        smc_tbd/aresetn \
    ] {
        connect_bd_net [get_bd_pins rst_pl_100m/peripheral_aresetn] [get_bd_pins $rst_pin]
    }

    # AXI-Lite Control Plane: ap_ctrl/IRQ at 0x8002_0000, DDR pointer args at 0x8003_0000
    connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M02_AXI] [get_bd_intf_pins tbd_2p1d_0/s_axi_CTRL]
    connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M03_AXI] [get_bd_intf_pins tbd_2p1d_0/s_axi_control]

    # Dedicated HP1 LPDDR4 Data Plane (isolated from Radar AXI-DMA on HP0)
    connect_bd_intf_net [get_bd_intf_pins tbd_2p1d_0/m_axi_GMEM_IO] [get_bd_intf_pins smc_tbd/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins tbd_2p1d_0/m_axi_GMEM_WS] [get_bd_intf_pins smc_tbd/S01_AXI]
    connect_bd_intf_net [get_bd_intf_pins smc_tbd/M00_AXI]           [get_bd_intf_pins zynq_ps/S_AXI_HP1_FPD]

    # Neural TBD Done Interrupt -> PS IRQ0[2]
    connect_bd_net [get_bd_pins tbd_2p1d_0/interrupt] [get_bd_pins xlconcat_irq/In2]
}

# 7. Optional Co-Hosted Level 3 Click IMU Hardware-Timestamped SPI Master (0x8004_0000)
if {$enable_click_imu} {
    create_bd_cell -type module -reference imu_spi_bd_wrap imu_spi_0
    connect_bd_net $pl_clk_src [get_bd_pins imu_spi_0/aclk]
    connect_bd_net [get_bd_pins rst_pl_100m/peripheral_aresetn] [get_bd_pins imu_spi_0/aresetn]

    set imu_mi_idx  [expr {$enable_tbd_ai ? 4 : 2}]
    set imu_irq_idx [expr {$enable_tbd_ai ? 3 : 2}]
    connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M0${imu_mi_idx}_AXI] [get_bd_intf_pins imu_spi_0/s_axi]
    connect_bd_net [get_bd_pins imu_spi_0/irq_drdy_done_o] [get_bd_pins xlconcat_irq/In${imu_irq_idx}]

    # External MikroE Click (mikroBUS) 1.8 V HD-bank ports matching hw/constraints/zub1cg_click_imu.xdc
    create_bd_port -dir O click_spi_sck_o
    create_bd_port -dir O click_spi_mosi_o
    create_bd_port -dir I click_spi_miso_i
    create_bd_port -dir O click_spi_cs_n_o
    create_bd_port -dir I click_imu_drdy_i
    create_bd_port -dir O click_imu_rst_n_o

    connect_bd_net [get_bd_pins imu_spi_0/spi_sck_o]   [get_bd_ports click_spi_sck_o]
    connect_bd_net [get_bd_pins imu_spi_0/spi_mosi_o]  [get_bd_ports click_spi_mosi_o]
    connect_bd_net [get_bd_ports click_spi_miso_i]     [get_bd_pins imu_spi_0/spi_miso_i]
    connect_bd_net [get_bd_pins imu_spi_0/spi_cs_n_o]  [get_bd_ports click_spi_cs_n_o]
    connect_bd_net [get_bd_ports click_imu_drdy_i]     [get_bd_pins imu_spi_0/imu_drdy_i]
    connect_bd_net [get_bd_pins imu_spi_0/imu_rst_n_o] [get_bd_ports click_imu_rst_n_o]
}

# Assign Addresses (deterministic map matching sw/common/ipc_seqlock.h)
assign_bd_address -target_address_space /zynq_ps/Data [get_bd_addr_segs axi_dma_0/S_AXI_LITE/Reg] -offset 0x80000000 -range 64K
assign_bd_address -target_address_space /zynq_ps/Data [get_bd_addr_segs dsp_slot_0/s_axi/reg0]    -offset 0x80010000 -range 4K
if {$enable_tbd_ai} {
    assign_bd_address -target_address_space /zynq_ps/Data [get_bd_addr_segs tbd_2p1d_0/s_axi_CTRL/Reg]    -offset 0x80020000 -range 64K
    assign_bd_address -target_address_space /zynq_ps/Data [get_bd_addr_segs tbd_2p1d_0/s_axi_control/Reg] -offset 0x80030000 -range 64K
}
if {$enable_click_imu} {
    assign_bd_address -target_address_space /zynq_ps/Data [get_bd_addr_segs imu_spi_0/s_axi/reg0] -offset 0x80040000 -range 4K
}
assign_bd_address
puts "INFO: Assigned BD address segments:"
foreach seg [get_bd_addr_segs -hierarchical] {
    set off [get_property -quiet OFFSET $seg]
    set rng [get_property -quiet RANGE $seg]
    if {$off ne ""} {
        puts "  $seg  offset=$off  range=$rng"
    }
}

validate_bd_design
save_bd_design

# Synthesize BD globally so SystemVerilog module-reference slots (dsp_slot_0)
# cannot silently drop to unresolved OOC black boxes during opt_design (DRC INBB-3).
set bd_file "$build_dir/$proj_name/$proj_name.srcs/sources_1/bd/zub1cg_bd/zub1cg_bd.bd"
set_property synth_checkpoint_mode None [get_files $bd_file]
generate_target all [get_files $bd_file]

# Generate HDL top wrapper
make_wrapper -files [get_files $bd_file] -top
add_files -norecurse "$build_dir/$proj_name/$proj_name.gen/sources_1/bd/zub1cg_bd/hdl/zub1cg_bd_wrapper.v"
set_property top zub1cg_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1

puts "SUCCESS: ZUBoard 1CG Block Design ($proj_name) created at $build_dir/$proj_name"
