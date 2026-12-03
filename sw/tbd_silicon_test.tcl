# Silicon test of tbd_2p1d_0 (Phase 2B, stage2_radar_ai @100 MHz) via XSDB/JTAG.
# Loads golden X stacks into free DDR (0x2C000000+), runs the HLS core, dumps Y for host compare.
connect
targets -set -nocase -filter {name =~ "*A53*#0"}
set CTRL 0x80020000
set ARGS 0x80030000
set X   0x2C000000
set Y   0x2C100000
set WS  0x2C200000
proc rd {a} { return [lindex [mrd -force -value $a] 0] }
puts [format "AP_CTRL before = 0x%08x" [rd $CTRL]]
for {set s 0} {$s < 3} {incr s} {
    dow -data -force /tmp/tbd/x$s.bin $X
    mwr -force $Y 0xDEADBEEF 2048
    mwr -force [expr {$ARGS + 0x10}] $X ; mwr -force [expr {$ARGS + 0x14}] 0
    mwr -force [expr {$ARGS + 0x1C}] $Y ; mwr -force [expr {$ARGS + 0x20}] 0
    mwr -force [expr {$ARGS + 0x28}] $WS; mwr -force [expr {$ARGS + 0x2C}] 0
    set t0 [clock microseconds]
    mwr -force $CTRL 1
    set st 0
    for {set i 0} {$i < 2000} {incr i} {
        set st [rd $CTRL]
        if {$st & 0x2 || $st & 0x4} { break }
        after 1
    }
    set t1 [clock microseconds]
    puts [format "stack %d: AP_CTRL=0x%08x polls=%d wall=%.1f ms (JTAG-polled upper bound)" $s $st $i [expr {($t1-$t0)/1000.0}]]
    mrd -force -bin -file /tmp/tbd/hw_y$s.bin $Y 2048
}
disconnect

exit
