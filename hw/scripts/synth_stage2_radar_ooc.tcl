# ============================================================================
# Vivado 2024.2 Out-Of-Context (OOC) Synth + Place + Route for Stage 2 Radar PL
# Module: sv_radar_rdm_cfar_top (Range FFT -> BRAM Corner-Turn -> Doppler FFT
#                                -> Mag^2 -> 2D CA-CFAR + 3x3 NMS)
# Target: AMD Zynq UltraScale+ XCZU1CG-1SBVA484E (Avnet ZUBoard 1CG)
#
# Usage:
#   vivado -mode batch -source hw/scripts/synth_stage2_radar_ooc.tcl
# Optional env vars:
#   N_RANGE=64 M_PULSES=32 CLK_PERIOD_NS=10.0 RUN_TAG=64x32_100mhz
# ============================================================================

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize "$script_dir/../.."]

set n_range    64
set m_pulses   32
set clk_period 10.0
set run_tag    ""

if {[info exists ::env(N_RANGE)] && $::env(N_RANGE) ne ""}       { set n_range $::env(N_RANGE) }
if {[info exists ::env(M_PULSES)] && $::env(M_PULSES) ne ""}     { set m_pulses $::env(M_PULSES) }
if {[info exists ::env(CLK_PERIOD_NS)] && $::env(CLK_PERIOD_NS) ne ""} { set clk_period $::env(CLK_PERIOD_NS) }
if {[info exists ::env(RUN_TAG)] && $::env(RUN_TAG) ne ""} {
    set run_tag $::env(RUN_TAG)
} else {
    set freq_mhz [expr {int(round(1000.0 / $clk_period))}]
    set run_tag "${n_range}x${m_pulses}_${freq_mhz}mhz"
}

set out_dir "$repo_root/hw/build/stage2_radar_ooc/$run_tag"
file mkdir $out_dir

set part "xczu1cg-sbva484-1-e"
puts "=== Stage 2 Radar OOC Synth+Route: $run_tag (N_RANGE=$n_range, M_PULSES=$m_pulses, Tclk=${clk_period} ns, part=$part) ==="

set_part $part
set_param general.maxThreads 8

# Read SystemVerilog RTL
read_verilog -sv [list \
    "$repo_root/rtl/radar_rf/sv_fft_radix2.sv" \
    "$repo_root/rtl/radar_rf/sv_bram_corner_turn.sv" \
    "$repo_root/rtl/radar_rf/sv_ca_cfar_2d.sv" \
    "$repo_root/rtl/radar_rf/sv_radar_rdm_cfar_top.sv" \
]

# Create OOC clock constraint file
set xdc_file "$out_dir/ooc_clocks.xdc"
set fh [open $xdc_file "w"]
puts $fh "create_clock -name clk -period $clk_period \[get_ports clk\]"
puts $fh "set_property HD.CLK_SRC BUFGCE_X0Y0 \[get_ports clk\]"
close $fh
read_xdc -mode out_of_context $xdc_file

# Out-of-context synthesis
synth_design \
    -top sv_radar_rdm_cfar_top \
    -part $part \
    -mode out_of_context \
    -generic N_RANGE=$n_range \
    -generic M_PULSES=$m_pulses

report_utilization    -hierarchical -file "$out_dir/post_synth_util_hier.rpt"
report_utilization    -file "$out_dir/post_synth_util.rpt"
report_timing_summary -file "$out_dir/post_synth_timing.rpt"

# Implementation (opt -> place -> phys_opt -> route)
opt_design
place_design
phys_opt_design
route_design

report_utilization    -file "$out_dir/post_route_util.rpt"
report_utilization    -hierarchical -file "$out_dir/post_route_util_hier.rpt"
report_timing_summary -delay_type min_max -max_paths 10 -file "$out_dir/post_route_timing.rpt"
report_power          -file "$out_dir/post_route_power.rpt"

# Machine-readable summary line for scorecard parser
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
set fmax_mhz [expr {1000.0 / ($clk_period - $wns)}]

set summary_fh [open "$out_dir/summary.txt" "w"]
puts $summary_fh "run_tag=$run_tag"
puts $summary_fh "part=$part"
puts $summary_fh "n_range=$n_range"
puts $summary_fh "m_pulses=$m_pulses"
puts $summary_fh "clk_period_ns=$clk_period"
puts $summary_fh [format "wns_ns=%.4f" $wns]
puts $summary_fh [format "whs_ns=%.4f" $whs]
puts $summary_fh [format "fmax_mhz=%.2f" $fmax_mhz]
close $summary_fh

puts [format "=== RESULT [%s]: WNS=%.3f ns | WHS=%.3f ns | Est Fmax=%.1f MHz ===" $run_tag $wns $whs $fmax_mhz]
exit 0
