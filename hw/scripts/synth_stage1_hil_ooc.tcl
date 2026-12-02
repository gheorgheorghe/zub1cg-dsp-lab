# ============================================================================
# Vivado 2024.2 Out-Of-Context (OOC) Synth + Place + Route for Stage 1 MEMS HIL
# Module: mems_hil_top (3-cycle BRAM+DSP NCO + 4-lane 48x37 plant + pipelined PI)
# Target: AMD Zynq UltraScale+ XCZU1CG-1SBVA484E (Avnet ZUBoard 1CG)
# ============================================================================

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize "$script_dir/../.."]

set clk_period 5.0
set run_tag    "stage1_hil_200mhz"

if {[info exists ::env(CLK_PERIOD_NS)] && $::env(CLK_PERIOD_NS) ne ""} { set clk_period $::env(CLK_PERIOD_NS) }
if {[info exists ::env(RUN_TAG)] && $::env(RUN_TAG) ne ""}             { set run_tag $::env(RUN_TAG) }

set out_dir "$repo_root/hw/build/stage1_hil_ooc/$run_tag"
file mkdir $out_dir

set part "xczu1cg-sbva484-1-e"
puts "=== Stage 1 MEMS HIL OOC Synth+Route: $run_tag (Tclk=${clk_period} ns, part=$part) ==="

set_part $part
set_param general.maxThreads 8

read_verilog -sv [list \
    "$repo_root/rtl/common/sv_nco_cordic.sv" \
    "$repo_root/rtl/common/sv_lockin.sv" \
    "$repo_root/rtl/common/sv_pi_ctrl.sv" \
    "$repo_root/rtl/mems_hil/mems_plant_2dof.sv" \
    "$repo_root/rtl/mems_hil/mems_ctrl_top.sv" \
    "$repo_root/rtl/mems_hil/mems_hil_top.sv" \
]

set xdc_file "$out_dir/ooc_clocks.xdc"
set fh [open $xdc_file "w"]
puts $fh "create_clock -name clk -period $clk_period \[get_ports clk\]"
puts $fh "set_property HD.CLK_SRC BUFGCE_X0Y0 \[get_ports clk\]"
close $fh
read_xdc -mode out_of_context $xdc_file

synth_design \
    -top mems_hil_top \
    -part $part \
    -mode out_of_context

report_utilization    -hierarchical -file "$out_dir/post_synth_util_hier.rpt"
report_utilization    -file "$out_dir/post_synth_util.rpt"
report_timing_summary -file "$out_dir/post_synth_timing.rpt"

opt_design
place_design
phys_opt_design
route_design

report_utilization    -file "$out_dir/post_route_util.rpt"
report_utilization    -hierarchical -file "$out_dir/post_route_util_hier.rpt"
report_timing_summary -delay_type min_max -max_paths 10 -file "$out_dir/post_route_timing.rpt"

set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
set fmax_mhz [expr {1000.0 / ($clk_period - $wns)}]

set summary_fh [open "$out_dir/summary.txt" "w"]
puts $summary_fh "run_tag=$run_tag"
puts $summary_fh "part=$part"
puts $summary_fh "clk_period_ns=$clk_period"
puts $summary_fh [format "wns_ns=%.4f" $wns]
puts $summary_fh [format "whs_ns=%.4f" $whs]
puts $summary_fh [format "fmax_mhz=%.2f" $fmax_mhz]
close $summary_fh

puts [format "=== RESULT (%s): WNS=%.3f ns | WHS=%.3f ns | Est Fmax=%.1f MHz ===" $run_tag $wns $whs $fmax_mhz]
exit 0
