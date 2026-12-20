# ============================================================================
# Vivado 2024.2 Full Build Script: BD -> Synth -> Impl -> Bitstream -> .xsa
# ============================================================================
set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize "$script_dir/../.."]
set build_dir  "$repo_root/hw/build"

source "$script_dir/create_bd.tcl"

set jobs 8
if {[info exists ::env(JOBS)] && $::env(JOBS) ne ""} {
    set jobs $::env(JOBS)
}

set max_threads 4
if {[info exists ::env(MAX_THREADS)] && $::env(MAX_THREADS) ne ""} {
    set max_threads $::env(MAX_THREADS)
}
set_param general.maxThreads $max_threads
puts "INFO: Vivado general.maxThreads=$max_threads, launch_runs -jobs $jobs"

# Run Synthesis
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
set synth_status [get_property STATUS [get_runs synth_1]]
if {[get_property PROGRESS [get_runs synth_1]] ne "100%" || ![string match "*Complete!*" $synth_status]} {
    error "ERROR: Synthesis failed! (STATUS=$synth_status)"
}

# Fail-fast post-synthesis structural invariant gate (guards DSP48E2 RND retiming & latches)
open_run synth_1
source "$script_dir/check_synth_invariants.tcl"
close_design

# Enable pre-route and post-route physical optimization for 200-250 MHz timing closure
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
if {$pl_clk_mhz >= 240} {
    puts "INFO: Applying high-Fmax (>=240 MHz) Explore / AggressiveExplore impl_1 directives"
    set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE Explore [get_runs impl_1]
    set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE ExtraPostPlacementOpt [get_runs impl_1]
    set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
    set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE Explore [get_runs impl_1]
    set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
}

# Run Implementation & Bitstream
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
set impl_status [get_property STATUS [get_runs impl_1]]
if {[get_property PROGRESS [get_runs impl_1]] ne "100%" || ![string match "*Complete!*" $impl_status]} {
    error "ERROR: Implementation / write_bitstream failed! (STATUS=$impl_status)"
}

# Open implemented design for reports and timing signoff
open_run impl_1
report_timing_summary -file "$build_dir/${proj_name}_timing_summary.rpt"
report_utilization    -file "$build_dir/${proj_name}_utilization.rpt"
report_utilization    -hierarchical -file "$build_dir/${proj_name}_hier_utilization.rpt"

set wns [get_property STATS.WNS [get_runs impl_1]]
set whs [get_property STATS.WHS [get_runs impl_1]]
puts "INFO: Final Worst Negative Slack (WNS) = $wns ns, Worst Hold Slack (WHS) = $whs ns"
if {$wns < 0.0} {
    error "ERROR: Setup timing failed with WNS = $wns ns!"
}
if {$whs < 0.0} {
    error "ERROR: Hold timing failed with WHS = $whs ns!"
}

# Copy standalone bitstream alongside .xsa for convenient deployment/archival
set bit_src "$build_dir/$proj_name/$proj_name.runs/impl_1/zub1cg_bd_wrapper.bit"
if {[file exists $bit_src]} {
    file copy -force $bit_src "$build_dir/${proj_name}.bit"
    puts "INFO: Exported standalone bitstream $build_dir/${proj_name}.bit"
}

# Export Hardware Platform (.xsa) with Bitstream for Vitis 2024.2
write_hw_platform -fixed -include_bit -force -file "$build_dir/${proj_name}.xsa"
puts "SUCCESS: Exported $build_dir/${proj_name}.xsa"
