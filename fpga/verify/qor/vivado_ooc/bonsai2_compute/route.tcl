# Integrated experimental route only. Never writes a bitstream.
if {$argc < 5 || $argc > 7} {
    error "usage: route.tcl <source_root> <out_dir> <variant> <period_ns> <clock_site_or_auto> [checkpoint] [preconstraint|routed]"
}
set source_root [file normalize [lindex $argv 0]]
set out_dir [file normalize [lindex $argv 1]]
set variant [lindex $argv 2]
set period [lindex $argv 3]
set clock_site [lindex $argv 4]
set resume_checkpoint [lindex $argv 5]
set resume_stage [lindex $argv 6]
if {$resume_stage eq ""} {set resume_stage preconstraint}
if {$resume_stage ni {preconstraint routed}} {error "invalid resume stage"}
set part xck26-sfvc784-2LV-c
set top bonsai2_compute_integrated
set modes [dict create baseline {0 0} combined {1 1} tile {1 0} fast {0 1}]
if {![dict exists $modes $variant]} {error "unsupported variant $variant"}
lassign [dict get $modes $variant] tiled fast
set_param general.maxThreads 4
file mkdir $out_dir
set metrics [dict create intent route_only variant $variant top $top part $part \
    vivado_version [version -short] period_ns $period max_threads 4 \
    fwht_tile $tiled fast_scratch $fast bitstream_generated 0 \
    place_directive AltSpreadLogic_high phys_opt_directive AggressiveExplore route_directive Explore]

proc write_text {path value} {
    set f [open $path w]; puts $f $value; close $f
}
proc save_metrics {} {
    global out_dir metrics
    set f [open [file join $out_dir metrics.tsv] w]
    puts $f "key\tvalue"
    dict for {key value} $metrics {puts $f "$key\t$value"}
    close $f
}
proc used {report label} {
    set pattern [format {\|[[:space:]]*%s[[:space:]]*\|[[:space:]]*([0-9.]+)[[:space:]]*\|} $label]
    if {![regexp -- $pattern $report -> value]} {error "missing utilization field $label"}
    return $value
}
proc timing_count {report name} {
    set pattern [format {checking[[:space:]]+%s[[:space:]]+\(([0-9]+)\)} $name]
    if {![regexp -- $pattern $report -> value]} {error "missing timing check $name"}
    return $value
}
proc audit_boundary {stage} {
    global out_dir metrics
    set inputs [get_ports -filter {DIRECTION == IN && NAME != clk}]
    set outputs [get_ports -filter {DIRECTION == OUT}]
    set incoming [all_fanout -flat -endpoints_only $inputs]
    set outgoing [all_fanin -flat -startpoints_only $outputs]
    foreach pair [list [list input $incoming boundary_in_*] [list output $outgoing boundary_out_*]] {
        lassign $pair role endpoints pattern
        if {![llength $endpoints]} {error "$stage has no $role boundary endpoints"}
        set lines {}
        foreach endpoint $endpoints {
            set cells [get_cells -quiet -of_objects $endpoint]
            if {[llength $cells] != 1} {error "$stage $role bypasses boundary at $endpoint"}
            set cell [lindex $cells 0]
            if {$role eq "output" && [get_property REF_NAME $cell] in {GND VCC}} {continue}
            if {![string match $pattern [file tail [get_property NAME $cell]]] ||
                ![string match FD* [get_property REF_NAME $cell]]} {
                error "$stage $role boundary is not a sampled flop: $endpoint ($cell)"
            }
            lappend lines "$endpoint\t$cell\t[get_property REF_NAME $cell]"
        }
        write_text [file join $out_dir ${stage}_${role}_boundary.tsv] [join $lines \n]
        dict set metrics ${stage}.${role}_boundary_endpoints [llength $endpoints]
    }
}
proc check_resources {stage} {
    global out_dir metrics tiled
    set counts [dict create]
    foreach cell [get_cells -hierarchical -filter {IS_PRIMITIVE == 1}] {
        dict incr counts [get_property REF_NAME $cell]
    }
    set f [open [file join $out_dir ${stage}_primitive_counts.tsv] w]
    puts $f "primitive\tcount"
    foreach name [lsort [dict keys $counts]] {puts $f "$name\t[dict get $counts $name]"}
    close $f
    set dot [get_cells -quiet -hierarchical -filter \
        {IS_PRIMITIVE == 1 && REF_NAME == DSP48E2 && NAME =~ *u_dot*}]
    set boxes [get_cells -quiet -hierarchical -filter {IS_BLACKBOX == 1}]
    dict set metrics ${stage}.dot_dsps [llength $dot]
    dict set metrics ${stage}.blackboxes [llength $boxes]
    if {[llength $dot] != 512 || [llength $boxes] != 0} {error "$stage DSP/blackbox contract failed"}
    foreach {name expected} [list URAM288 8 RAMB36E2 [expr {32+4*$tiled}]] {
        if {![dict exists $counts $name] || [dict get $counts $name] != $expected} {
            error "$stage expected $expected $name primitives"
        }
    }
    # phys_opt may route high-fanout data/control through additional BUFGs.
    # Keep the actual clock source exact and audit those extra nets as data.
    set clock_cell [get_cells -quiet u_clock]
    if {[llength $clock_cell] != 1 || [get_property REF_NAME $clock_cell] ne "BUFGCE"} {error "$stage missing clock buffer"}
    set globals [get_cells -quiet -hierarchical -filter {IS_PRIMITIVE == 1 && REF_NAME =~ BUFG*}]
    set f [open [file join $out_dir ${stage}_global_buffers.tsv] w]
    puts $f "cell\tprimitive\tsite\tinput_net\toutput_net\tclocks"
    foreach cell $globals {
        set ip [get_pins -of_objects $cell -filter {REF_PIN_NAME == I}]
        set op [get_pins -of_objects $cell -filter {REF_PIN_NAME == O}]
        set clocks [get_clocks -quiet -of_objects $op]
        if {$cell eq "u_clock"} {
            if {$clocks ne "clk"} {error "$stage main buffer lost clk"}
        } elseif {[llength $clocks] != 0} {error "$stage unexpected extra buffered clock $cell"}
        puts $f "$cell\t[get_property REF_NAME $cell]\t[get_property LOC $cell]\t[get_nets -quiet -of_objects $ip]\t[get_nets -quiet -of_objects $op]\t$clocks"
    }
    close $f
    dict set metrics ${stage}.global_buffers [llength $globals]
    set util [report_utilization -return_string]
    write_text [file join $out_dir utilization_${stage}.rpt] $util
    report_utilization -hierarchical -file [file join $out_dir utilization_${stage}_hier.rpt]
    foreach {key label} {lut {CLB LUTs\*?} ff {Register as Flip Flop} dsp DSPs bram36 {RAMB36/FIFO\*?} bram18 RAMB18 uram URAM} {
        dict set metrics ${stage}.${key} [used $util $label]
    }
}
proc scratch_paths {stage} {
    global out_dir metrics
    foreach bus {scratch_req_control scratch_req_data scratch_req_valid scratch_rsp_data scratch_rsp_valid} {
        set nets [get_nets -quiet -filter "NAME =~ ${bus}*"]
        if {![llength $nets]} {error "$stage lost timing anchor $bus"}
        foreach kind {setup hold} {
            set paths [get_timing_paths -quiet -$kind -through $nets -max_paths 10 -unique_pins]
            if {![llength $paths]} {error "$stage has no constrained $kind paths through $bus"}
            dict set metrics ${stage}.${bus}.${kind}_paths [llength $paths]
            dict set metrics ${stage}.${bus}.${kind}_slack [get_property SLACK [lindex $paths 0]]
            report_timing -delay_type [expr {$kind eq "setup" ? "max" : "min"}] -through $nets \
                -max_paths 10 -unique_pins -path_type full_clock_expanded \
                -file [file join $out_dir ${stage}_${bus}_${kind}.rpt]
        }
    }
}

if {$resume_stage eq "routed"} {
    if {$resume_checkpoint eq ""} {error "routed resume requires checkpoint"}
    open_checkpoint $resume_checkpoint
    if {[get_property PART [current_design]] ne $part} {error "resume part mismatch"}
    if {[get_property PERIOD [get_clocks clk]] != $period} {error "resume period mismatch"}
    set f [open [file join [file dirname $resume_checkpoint] resume_metrics.tsv] r]
    set old_metrics [read $f]; close $f
    foreach line [lrange [split $old_metrics \n] 1 end] {
        if {$line eq ""} {continue}
        set tab [string first "\t" $line]
        dict set metrics [string range $line 0 [expr {$tab-1}]] [string range $line [expr {$tab+1}] end]
    }
    if {[dict get $metrics variant] ne $variant || [dict get $metrics clock_site] ne $clock_site} {error "resume metrics mismatch"}
    dict set metrics resumed_routed 1
    puts "ROUTE_REPORT_RESUME variant=$variant checkpoint=$resume_checkpoint"
} else {
set defines {PENZAI_XILINX_DSP48E2 BONSAI2_OOC_BUFGCE}
if {$fast} {lappend defines BONSAI2_FAST_SCRATCH}
dict set metrics verilog_defines $defines
if {$resume_checkpoint eq ""} {
create_project -in_memory -part $part
set defines {PENZAI_XILINX_DSP48E2 BONSAI2_OOC_BUFGCE}
if {$fast} {lappend defines BONSAI2_FAST_SCRATCH}
set_property verilog_define $defines [current_fileset]
dict set metrics verilog_defines $defines
set_property include_dirs [list [file join $source_root fpga rtl lib] \
    [file join $source_root fpga rtl vector]] [current_fileset]
set f [open [file join $source_root ooc_sources.f] r]
set sources [read $f]; close $f
foreach raw [split $sources \n] {
    set source [string trim $raw]
    if {$source eq "" || [string index $source 0] eq "#"} {continue}
    set path [file join $source_root $source]
    if {![file exists $path]} {error "missing frozen source $path"}
    if {[file extension $path] ne ".vh"} {read_verilog -sv $path}
}
write_text [file join $out_dir clock.xdc] "create_clock -name clk -period $period \[get_ports clk\]"
read_xdc [file join $out_dir clock.xdc]
puts "ROUTE_START variant=$variant period_ns=$period"
synth_design -mode out_of_context -part $part -top $top -flatten_hierarchy rebuilt \
    -generic FWHT_TILE=$tiled
# Preserve synthesis before constraint/report API checks so any reporting-only
# failure can be investigated without repeating a completed synthesis.
write_checkpoint -force [file join $out_dir preconstraint_synthesized.dcp]
} else {
    # The launcher verifies matching RTL, variant and clock provenance before
    # copying a checkpoint saved immediately after synth_design.
    open_checkpoint $resume_checkpoint
    if {[get_property PART [current_design]] ne $part} {error "resume part mismatch"}
    if {[get_property PERIOD [get_clocks clk]] != $period} {error "resume period mismatch"}
    puts "ROUTE_RESUME variant=$variant checkpoint=$resume_checkpoint"
}
dict set metrics resumed_preconstraint [expr {$resume_checkpoint ne ""}]

set sites [lsort -dictionary [get_sites -quiet -filter {SITE_TYPE == BUFGCE}]]
if {$clock_site eq "auto"} {set clock_site [lindex $sites [expr {[llength $sites]/2}]]}
if {$clock_site eq "" || [lsearch -exact $sites $clock_site] < 0} {error "invalid BUFGCE site $clock_site"}
set buffer [get_cells -quiet u_clock]
if {[llength $buffer] != 1 || [get_property REF_NAME $buffer] ne "BUFGCE"} {error "missing actual global clock buffer"}
set_property LOC $clock_site $buffer
# UG905 distinguishes an actual internal BUFG (routed here) from an
# external buffer modeled by HD.CLK_SRC. Do not invent a second clock source
# on the BUFG input: its track would contend with the actual buffer.
if {[get_property HD.CLK_SRC [get_ports clk]] ne ""} {error "unexpected external clock-buffer model"}
dict set metrics clock_model internal_routed_bufgce
dict set metrics clock_site $clock_site

# These are the only timing exceptions. Sampled reset/clear and every internal
# compute/adapter/arena path remain timed. Nominal zero I/O delays are declared
# solely to make external interface coverage explicit; those pin-to-boundary
# paths are exempt because this harness does not model a board interface.
audit_boundary synthesized
set inputs [get_ports -filter {DIRECTION == IN && NAME != clk}]
set outputs [get_ports -filter {DIRECTION == OUT}]
set in_cells [get_cells -hierarchical -filter {NAME =~ boundary_in_* && REF_NAME =~ FD*}]
set out_cells [get_cells -hierarchical -filter {NAME =~ boundary_out_* && REF_NAME =~ FD*}]
set in_d [get_pins -of_objects $in_cells -filter {REF_PIN_NAME == D}]
# Vivado timing launch points are sequential clock pins, not Q pins.
set out_c [get_pins -of_objects $out_cells -filter {REF_PIN_NAME == C}]
set_input_delay -clock clk -max 0 $inputs
set_input_delay -clock clk -min 0 $inputs
set_output_delay -clock clk -max 0 $outputs
set_output_delay -clock clk -min 0 $outputs
set_false_path -from $inputs -to $in_d
set_false_path -from $out_c -to $outputs
dict set metrics external_input_ports [llength $inputs]
dict set metrics external_output_ports [llength $outputs]
write_xdc -force [file join $out_dir resolved_constraints.xdc]
write_checkpoint -force [file join $out_dir synthesized.dcp]
report_exceptions -file [file join $out_dir exceptions_synthesized.rpt]
check_resources synthesized
scratch_paths synthesized
save_metrics

opt_design
place_design -directive AltSpreadLogic_high
phys_opt_design -directive AggressiveExplore
write_checkpoint -force [file join $out_dir placed.dcp]
route_design -directive Explore
write_checkpoint -force [file join $out_dir routed.dcp]
}
if {$resume_stage eq "routed"} {write_checkpoint -force [file join $out_dir routed.dcp]}

audit_boundary routed
check_resources routed
scratch_paths routed
if {[get_property LOC [get_cells u_clock]] ne $clock_site ||
    [get_property HD.CLK_SRC [get_ports clk]] ne ""} {error "clock site changed"}
report_clocks -file [file join $out_dir clocks.rpt]
report_clock_utilization -file [file join $out_dir clock_utilization.rpt]
report_exceptions -file [file join $out_dir exceptions_routed.rpt]
report_exceptions -coverage -file [file join $out_dir exception_coverage.rpt]
report_route_status -file [file join $out_dir route_status.rpt]
set fully_routed [report_route_status -boolean_check ROUTED_FULLY]
dict set metrics fully_routed $fully_routed
set checks [check_timing -verbose -return_string]
write_text [file join $out_dir check_timing.rpt] $checks
set failures {}
foreach name {no_clock unconstrained_internal_endpoints multiple_clock generated_clocks loops latch_loops} {
    set count [timing_count $checks $name]
    dict set metrics constraints.$name $count
    if {$count != 0} {lappend failures "$name=$count"}
}
foreach kind {setup hold} {
    set paths [get_timing_paths -quiet -$kind -max_paths 20 -unique_pins]
    if {![llength $paths]} {error "no routed $kind paths"}
    set slack [get_property SLACK [lindex $paths 0]]
    dict set metrics ${kind}_path_samples [llength $paths]
    dict set metrics ${kind}_slack_ns $slack
    report_timing -delay_type [expr {$kind eq "setup" ? "max" : "min"}] -max_paths 20 \
        -unique_pins -path_type full_clock_expanded -file [file join $out_dir ${kind}_paths.rpt]
    if {$slack < 0.0} {lappend failures "$kind slack=$slack"}
}
# One worst path per failing endpoint, not only a handful of critical paths.
# This makes failure attribution and total-negative-slack checks reproducible.
foreach kind {setup hold} {
    set bad [get_timing_paths -quiet -$kind -slack_lesser_than 0.0 -max_paths 100000 -nworst 1]
    if {[llength $bad] >= 100000} {error "failing endpoint report hit its cap"}
    set f [open [file join $out_dir ${kind}_failing_endpoints.tsv] w]
    puts $f "slack_ns\tstartpoint\tendpoint\tdata_path_delay_ns\tlogic_levels"
    set total 0.0
    foreach path $bad {
        set slack [get_property SLACK $path]
        set total [expr {$total+$slack}]
        puts $f "$slack\t[get_property STARTPOINT_PIN $path]\t[get_property ENDPOINT_PIN $path]\t[get_property DATAPATH_DELAY $path]\t[get_property LOGIC_LEVELS $path]"
    }
    close $f
    dict set metrics ${kind}_failing_endpoint_samples [llength $bad]
    dict set metrics ${kind}_sample_negative_slack_ns $total
}
set timing [report_timing_summary -delay_type min_max -max_paths 20 \
    -report_unconstrained -check_timing_verbose -return_string]
write_text [file join $out_dir timing_summary.rpt] $timing
set found 0
foreach line [split $timing \n] {
    if {[regexp {WNS\(ns\).*WHS\(ns\).*WPWS\(ns\)} $line]} {set found 1; continue}
    if {$found == 1 && [regexp {^[[:space:]]*-?[0-9]+\.[0-9]+} $line]} {
        set values [regexp -all -inline -- {-?[0-9]+(?:\.[0-9]+)?} $line]
        if {[llength $values] != 12} {error "unexpected timing summary columns"}
        if {[lindex $values 2] != 0} {lappend failures "failing setup endpoints=[lindex $values 2]"}
        if {[lindex $values 6] != 0} {lappend failures "failing hold endpoints=[lindex $values 6]"}
        dict set metrics setup_total_negative_slack_ns [lindex $values 1]
        dict set metrics setup_failing_endpoints [lindex $values 2]
        dict set metrics setup_total_endpoints [lindex $values 3]
        dict set metrics hold_total_negative_slack_ns [lindex $values 5]
        dict set metrics hold_failing_endpoints [lindex $values 6]
        dict set metrics hold_total_endpoints [lindex $values 7]
        dict set metrics pulse_width_slack_ns [lindex $values 8]
        dict set metrics pulse_width_failing_endpoints [lindex $values 10]
        dict set metrics pulse_width_total_endpoints [lindex $values 11]
        if {[lindex $values 8] < 0 || [lindex $values 10] != 0} {lappend failures "pulse-width violation"}
        set found 2; break
    }
}
if {$found != 2} {error "missing pulse-width summary"}
report_pulse_width -file [file join $out_dir pulse_width.rpt]
report_drc -file [file join $out_dir drc.rpt]
report_methodology -file [file join $out_dir methodology.rpt]
set drc_serious 0
set drc_file [open [file join $out_dir drc_violations.tsv] w]
puts $drc_file "name\tseverity\tdescription"
foreach violation [get_drc_violations -quiet] {
    set severity [get_property SEVERITY $violation]
    puts $drc_file "$violation\t$severity\t[get_property DESCRIPTION $violation]"
    if {[string tolower $severity] in {error {critical warning}}} {incr drc_serious}
}
close $drc_file
dict set metrics drc_serious $drc_serious
if {$drc_serious != 0} {lappend failures "serious DRC=$drc_serious"}
if {!$fully_routed} {lappend failures "not fully routed"}
dict set metrics status [expr {[llength $failures] ? "fail" : "pass"}]
dict set metrics failures [join $failures {; }]
save_metrics
puts "ROUTE_COMPLETE variant=$variant status=[dict get $metrics status] setup=[dict get $metrics setup_slack_ns] hold=[dict get $metrics hold_slack_ns]"
if {[llength $failures]} {error "routed qualification failed: [join $failures {; }]"}
