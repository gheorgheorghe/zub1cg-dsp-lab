# ============================================================================
# Post-Synthesis Structural Invariant Checker (runs right after synth_1)
#
# Guards against Vivado synthesis transformations that diverge from RTL sim:
#   1. Vivado 2024.2 DSP48E2 .RND retiming bug: absorbing a post-loop rounding
#      constant (+32 in `(acc_reg + 32) >>> 6`) into DSP48E2.RND with
#      OPMODE[8:7]=2'b10 injects +RND on *every* MAC cycle instead of once per
#      neuron (caused a +16,000 mdph bias on live silicon while Verilator
#      passed at 0 LSB).
#   2. Unintended inferred latches in Stage 1 PL custom modules.
#
# Usage:
#   - Sourced automatically by hw/scripts/build_bit.tcl right after synth_1.
#   - Standalone test against an existing checkpoint:
#       vivado -mode batch -source hw/scripts/check_synth_invariants.tcl \
#              -tclargs hw/build/zub1cg_stage1_mems/zub1cg_stage1_mems.runs/synth_1/zub1cg_bd_wrapper.dcp
# ============================================================================

set _standalone_opened 0
if {[info exists argc] && $argc >= 1} {
    set dcp_path [lindex $argv 0]
    if {[file exists $dcp_path]} {
        puts "INFO: Opening synthesis checkpoint for invariant check: $dcp_path"
        open_checkpoint $dcp_path
        set _standalone_opened 1
    }
}

set inv_errors 0

# 1. Check every DSP48E2 inside u_pl_tcn (on-chip INT8 TCN accumulator)
set tcn_dsps [get_cells -quiet -hier -filter {REF_NAME == DSP48E2 && NAME =~ *u_pl_tcn*}]
puts "INFO: (check_synth_invariants) Checking [llength $tcn_dsps] DSP48E2 cell(s) in *u_pl_tcn*..."
foreach d $tcn_dsps {
    set rnd_val  [get_property -quiet RND $d]
    set preg_val [get_property -quiet PREG $d]
    set opreg    [get_property -quiet OPMODEREG $d]
    puts "  DSP $d : PREG=$preg_val OPMODEREG=$opreg RND=$rnd_val"

    # Reject any non-zero RND constant on a TCN DSP48E2 (normalise hex/bit formats)
    set rnd_norm [string toupper $rnd_val]
    if {$rnd_norm ne "" && $rnd_norm ne "48'H000000000000" && $rnd_norm ne "0"} {
        puts "ERROR: (check_synth_invariants) $d has non-zero RND=$rnd_val!"
        puts "       Vivado absorbed a post-accumulation rounding constant into per-MAC DSP48E2.RND."
        puts "       Fold rounding (+32) once into the bias ROM instead of after acc_reg."
        incr inv_errors
    }

    # Verify W-mux OPMODE[8:7] is never tied to 2'b10 (RND) on an accumulator
    set p7 [get_pins -quiet "$d/OPMODE[7]"]
    set p8 [get_pins -quiet "$d/OPMODE[8]"]
    if {$p7 ne "" && $p8 ne ""} {
        set n7 [get_nets -quiet -of_objects $p7]
        set n8 [get_nets -quiet -of_objects $p8]
        if {[string match "*<const0>*" $n7] && [string match "*<const1>*" $n8]} {
            puts "ERROR: (check_synth_invariants) $d has OPMODE\[8:7\] hardwired to 2'b10 (RND)!"
            incr inv_errors
        }
    }
}

# 2. Check for unintended latches inside u_pl_tcn
set tcn_latches [get_cells -quiet -hier -filter {REF_NAME =~ LDCE* && NAME =~ *u_pl_tcn*}]
if {[llength $tcn_latches] > 0} {
    puts "ERROR: (check_synth_invariants) Found [llength $tcn_latches] inferred latch(es) in *u_pl_tcn*!"
    incr inv_errors
}

if {$inv_errors > 0} {
    error "ERROR: Post-synthesis invariant check FAILED with $inv_errors violation(s)!"
}

puts "PASS: (check_synth_invariants) All post-synthesis DSP48E2 & latch invariants passed."
