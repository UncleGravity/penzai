# Run after route_design with the reviewed 100 MHz base and +56 step sampler.
# Supply the output directory as $outdir. Preserve Vivado's native uncertainty
# and flight delays in the board reports. Budget only the adverse PS shifts
# on paths internal to the FPGA, as the datasheet has no dynamic phase shift.
proc unique_cell {suffix} {
    set c [get_cells -hier -filter "NAME =~ */$suffix"]
    if {[llength $c] != 1} {error "Expected one routed $suffix, found $c"}
    return $c
}
proc reg_clock {cell} {
    set c [get_clocks -of_objects [get_pins $cell/C]]
    if {[llength $c] != 1 || abs([get_property PERIOD $c] - 10.0) > 0.001} {
        error "Expected a single 100 MHz clock at $cell"
    }
    return $c
}
set mmcm [unique_cell sampling_clock/mmcm]
foreach {property value} {DIVCLK_DIVIDE 1 CLKFBOUT_MULT_F 10 CLKOUT0_DIVIDE_F 10 CLKOUT0_PHASE 0 CLKOUT1_DIVIDE 10 CLKOUT1_PHASE 36 CLKOUT2_DIVIDE 10 CLKOUT2_PHASE 144} {
    if {abs([get_property $property $mmcm] - $value) > 0.0001} {error "Unexpected MMCM $property"}
}
if {![get_property CLKOUT0_USE_FINE_PS $mmcm] || [get_property CLKOUT1_USE_FINE_PS $mmcm] ||
    [get_property CLKOUT2_USE_FINE_PS $mmcm] || [get_property CLKFBOUT_USE_FINE_PS $mmcm]} {
    error "Only the return sampler may shift"
}
if {[llength [get_ports]] != 54 || [get_property PULLTYPE [get_ports if_power_good_n]] ne "PULLUP"} {
    error "Physical bridge pin count or power-good pullup changed"
}
# A fitted R80 would put two outputs on this wire. Check the implemented
# driver, including the data input of the pad buffer, before writing an image.
set guard [get_ports irq]
if {[get_property DIRECTION $guard] ne "OUT" || [get_property PACKAGE_PIN $guard] ne "AB14" ||
    [get_property IOSTANDARD $guard] ne "LVCMOS33" || [get_property DRIVE $guard] ne "4" ||
    [get_property SLEW $guard] ne "SLOW"} {
    error "Incorrect polling guard pin or electrical settings"
}
set buf [get_cells -of_objects [get_nets -of_objects $guard] -filter {REF_NAME == OBUF}]
if {[llength $buf] != 1} {error "Expected one IRQ output buffer, found $buf"}
set wire_to_pad [get_nets -segments -of_objects [get_pins $buf/I]]
set sources [get_pins -leaf -of_objects $wire_to_pad -filter {DIRECTION == OUT}]
if {[llength $sources] != 1 || [get_property REF_NAME [get_cells -of_objects $sources]] ne "GND"} {
    error "AB14 must be hardwired low, found $sources"
}
set receipt [open "$outdir/irq-guard.tsv" w]
puts $receipt "port\tball\tdrive\tslew\tconstant"
puts $receipt "irq\tAB14\t4\tSLOW\t0"
close $receipt

set base [reg_clock [unique_cell u_host/predicted_link_clk_reg]]
set sample [get_clocks -of_objects [get_pins $mmcm/CLKOUT0]]
set captures [get_cells -hier -filter {NAME =~ */u_host/sampled_* && REF_NAME =~ FD*}]
if {[llength $captures] != 10} {error "Expected 10 return samplers"}
foreach c $captures {
    if {[reg_clock $c] ne $sample || [get_property IS_C_INVERTED $c] ni {1 true 1'b1}} {error "Wrong sampler edge on $c"}
}
set f [open "$outdir/launch-topology.tsv" w]
puts $f "early_source\tlate_source\tor_cell\tinit"
foreach {branch index} {early 1 late 2} {
    set cell [unique_cell u_host/link_clock_${branch}_reg]
    set q($branch) [get_pins $cell/Q]
    set launch($branch) [reg_clock $cell]
    set sinks [get_pins -leaf -of_objects [get_nets -of_objects $q($branch)] -filter {DIRECTION == IN}]
    set gate($branch) [get_cells -of_objects $sinks -filter {REF_NAME == LUT2}]
    if {[reg_clock $cell] ne [get_clocks -of_objects [get_pins $mmcm/CLKOUT$index]] ||
        [get_property IS_C_INVERTED $cell] ni {0 false 1'b0 {}}} {error "Wrong $branch launch clock"}
}
if {[llength $gate(early)] != 1 || $gate(early) ne $gate(late) || [get_property INIT $gate(early)] ne "4'hE"} {
    error "Expected a single OR gate on the paired launch"
}
puts $f "$q(early)\t$q(late)\t$gate(early)\t4'hE"
close $f
foreach corner {Slow Fast} {
    set other [expr {$corner eq "Slow" ? "Fast" : "Slow"}]
    config_timing_corners -corner $corner -delay_type min_max
    config_timing_corners -corner $other -delay_type none
    foreach delay {max min} {
        foreach edge {rise fall} {
            foreach branch {early late} {
                report_timing -from $q($branch) -${edge}_to [get_ports link_clk] -delay_type $delay -max_paths 1 -nworst 1 -path_type full_clock_expanded -input_pins -file "$outdir/clock-${corner}-${delay}-${edge}-${branch}.rpt"
            }
        }
    }
}
config_timing_corners -corner Slow -delay_type min_max
config_timing_corners -corner Fast -delay_type min_max
set_clock_uncertainty -setup 2.5 -from $sample -to $base
set_clock_uncertainty -hold 2.5 -from $base -to $sample
report_timing_summary -delay_type min_max -report_unconstrained -file "$outdir/shifted.rpt"
set f [open "$outdir/sampler-timing.tsv" w]
puts $f "base\tsample\tearly\tlate\tfrom\tto\tdelay\tslack_ns"
foreach {from to} [list $base $sample $sample $base] {
    foreach delay {max min} {
        set paths [get_timing_paths -from $from -to $to -delay_type $delay -max_paths 1]
        if {[llength $paths] != 1} {error "Missing path from $from to $to"}
        puts $f "$base\t$sample\t$launch(early)\t$launch(late)\t$from\t$to\t$delay\t[get_property SLACK $paths]"
    }
}
close $f
foreach delay {max min} {
    set worst [get_timing_paths -delay_type $delay -max_paths 1]
    if {[llength $worst] != 1 || [get_property SLACK $worst] < 0} {error "Timing failed with +2.5 ns sampler shift ($delay)"}
}
if {[llength [get_drc_violations -quiet -filter {SEVERITY == Error}]]} {error "Bridge DRC errors"}
set_clock_uncertainty -setup 0.0 -from $sample -to $base
set_clock_uncertainty -hold 0.0 -from $base -to $sample
puts "Verified 10 return samplers, paired clock output and runtime phase budget."
