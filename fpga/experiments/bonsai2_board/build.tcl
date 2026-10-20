# Opt-in experimental KR260 build. Production fpga/build remains unchanged.
# The caller supplies a closed frozen source tree and a unique output directory.
if {$argc < 4 || $argc > 5} {error "usage: build.tcl SOURCE_ROOT OUT_DIR MHz route-only|bitstream ?ROUTED_DCP?"}
set source_root [file normalize [lindex $argv 0]]
set outdir [file normalize [lindex $argv 1]]
set fclk_mhz [lindex $argv 2]
set intent [lindex $argv 3]
set resume [lindex $argv 4]
if {![regexp {^[0-9]+$} $fclk_mhz] || $fclk_mhz < 1 || $intent ni {route-only bitstream}} {error "invalid build options"}
set part xck26-sfvc784-2LV-c
set board xilinx.com:kr260_som:part0:1.1
set bd design_1
set proj bonsai2_board
set ps_fclk_mhz 99.999001
set_param general.maxThreads 4
file mkdir $outdir
set metrics [dict create top bonsai2_top part $part board $board intent $intent vivado_version [version -short] requested_mhz $fclk_mhz \
    place_directive AltSpreadLogic_high phys_opt_directive AggressiveExplore route_directive Explore extra_signoff_margin_ns 0 bitstream_generated 0]
proc textfile {path value} {set f [open $path w];puts $f $value;close $f}
proc save_metrics {} {global outdir metrics;set f [open [file join $outdir metrics.tsv] w];puts $f "key\tvalue";dict for {k v} $metrics {puts $f "$k\t$v"};close $f}
proc count_check {report key} {if {![regexp [format {checking[[:space:]]+%s[[:space:]]+\(([0-9]+)\)} $key] $report -> value]} {error "missing timing check $key"};return $value}
proc early_timing_hook {stage} {
    global outdir
    set path [file join $outdir ${stage}_reports.tcl]
    set f [open $path w]
    puts $f {# Diagnostic estimates only; final routed signoff remains authoritative.}
    puts $f [list set b2_diag_prefix [file join $outdir $stage]]
    puts $f {
set b2_diag_status [open ${b2_diag_prefix}_report_status.txt w]
foreach {b2_diag_label b2_diag_command} [list \
    summary [list report_timing_summary -delay_type min_max -max_paths 5 -report_unconstrained \
        -file ${b2_diag_prefix}_timing_summary.rpt] \
    setup [list report_timing -delay_type max -max_paths 10 -unique_pins \
        -path_type full_clock_expanded -file ${b2_diag_prefix}_setup_paths.rpt]] {
    if {[catch {eval $b2_diag_command} b2_diag_error]} {
        puts $b2_diag_status "$b2_diag_label ERROR: $b2_diag_error"
        puts "WARNING: Bonsai2 early timing report $b2_diag_label failed: $b2_diag_error"
    } else {
        puts $b2_diag_status "$b2_diag_label PASS"
    }
}
close $b2_diag_status
}
    close $f
    return $path
}
proc utilization {stage} {
    global outdir metrics
    set report [report_utilization -return_string];textfile [file join $outdir utilization_${stage}.rpt] $report
    report_utilization -hierarchical -file [file join $outdir utilization_${stage}_hier.rpt]
    set counts [dict create]
    foreach cell [get_cells -hierarchical -filter {IS_PRIMITIVE == 1}] {dict incr counts [get_property REF_NAME $cell]}
    set f [open [file join $outdir ${stage}_primitives.tsv] w];puts $f "primitive\tcount"
    foreach type [lsort [dict keys $counts]] {puts $f "$type\t[dict get $counts $type]"};close $f
    set dot [get_cells -quiet -hierarchical -filter {IS_PRIMITIVE == 1 && REF_NAME == DSP48E2 && NAME =~ *projection/u_engine/u_dot/*}]
    set boxes [get_cells -quiet -hierarchical -filter {IS_BLACKBOX == 1}]
    dict set metrics ${stage}.projection_dsps [llength $dot]
    dict set metrics ${stage}.blackboxes [llength $boxes]
    if {[llength $dot] != 512 || [llength $boxes] != 0} {error "$stage projection/blackbox contract"}
    if {![dict exists $counts URAM288] || [dict get $counts URAM288] != 8} {error "$stage expected eight resident URAM banks"}
    foreach {key label} {lut {CLB LUTs\*?} ff {Register as Flip Flop} dsp DSPs bram {Block RAM Tile} uram URAM} {
        if {![regexp [format {\|[[:space:]]*%s[[:space:]]*\|[[:space:]]*([0-9.]+)[[:space:]]*\|} $label] $report -> used]} {error "missing utilization $label"}
        dict set metrics ${stage}.${key} $used
    }
    save_metrics
}
if {$resume ne ""} {
    open_checkpoint $resume
    if {[get_property PART [current_design]] ne $part} {error "resume part mismatch"}
    dict set metrics resumed_routed 1
} else {
    create_project $proj [file normalize ./$proj] -part $part
    set_property board_part $board [current_project]
    set_property target_language Verilog [current_project]
    set_property verilog_define {PENZAI_XILINX_DSP48E2} [get_filesets sources_1]
    set sources [open [file join $source_root sources.f] r]
    set include_dirs {}
    while {[gets $sources relative] >= 0} {
        if {$relative eq "" || [string index $relative 0] eq "#"} {continue}
        if {[file pathtype $relative] ne "relative" || [regexp {(^|/)\.\.?(/|$)|[[:space:]\\]} $relative]} {error "invalid source path $relative"}
        set path [file join $source_root $relative]
        if {![file exists $path]} {error "missing source $path"}
        add_files -norecurse $path
        if {[file extension $path] eq ".vh"} {
            set_property file_type "Verilog Header" [get_files $path]
        } elseif {$relative ne "fpga/experiments/bonsai2_board/top.v"} {
            # Experimental leaves use SystemVerilog sized casts even when their
            # established source filename ends in .v. Only the plain-Verilog
            # IP Integrator module-reference shell must retain Verilog type.
            set_property file_type SystemVerilog [get_files $path]
        }
        lappend include_dirs [file dirname $path]
    }
    close $sources
    set_property include_dirs [lsort -unique $include_dirs] [get_filesets sources_1]
    update_compile_order -fileset sources_1
create_bd_design $bd

# ---- Processing system ------------------------------------------------------
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset 1} [get_bd_cells ps]

# HPC0 carries the shared read/write DMA; HPC1 fetches resident plans. HP0..HP3 carry the shared
# four-port reader. Every native memory interface is128-bit/40-bit addressed.
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__S_AXI_GP0 {1} \
    CONFIG.PSU__USE__S_AXI_GP1 {1} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__USE__S_AXI_GP4 {1} \
    CONFIG.PSU__USE__S_AXI_GP5 {1} \
    CONFIG.PSU__SAXIGP0__DATA_WIDTH {128} \
    CONFIG.PSU__SAXIGP1__DATA_WIDTH {128} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} \
    CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
    CONFIG.PSU__SAXIGP5__DATA_WIDTH {128} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
    CONFIG.PSU__TTC0__PERIPHERAL__ENABLE {1} \
    CONFIG.PSU__TTC0__WAVEOUT__ENABLE {1} \
    CONFIG.PSU__TTC0__WAVEOUT__IO {EMIO} \
] [get_bd_cells ps]

# KR260 fan gate on TTC0 channel 2.
create_bd_cell -type ip -vlnv xilinx.com:ip:xlslice:* fan_ttc0_ch2
set_property -dict [list CONFIG.DIN_WIDTH {3} CONFIG.DIN_FROM {2} CONFIG.DIN_TO {2}] \
    [get_bd_cells fan_ttc0_ch2]
create_bd_port -dir O fan_en_b
connect_bd_net [get_bd_pins ps/emio_ttc0_wave_o] [get_bd_pins fan_ttc0_ch2/Din]
connect_bd_net [get_bd_pins fan_ttc0_ch2/Dout]   [get_bd_ports fan_en_b]

# ---- Fabric clock ------------------------------------------------------------
# One clock drives the token core and both control/memory AXI fabrics.
create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:* clk_wiz
set_property -dict [list \
    CONFIG.PRIM_IN_FREQ $ps_fclk_mhz \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $fclk_mhz \
    CONFIG.USE_LOCKED {true} \
    CONFIG.USE_RESET {false} \
] [get_bd_cells clk_wiz]
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins clk_wiz/clk_in1]
set fclk_pin "clk_wiz/clk_out1"

create_bd_cell -type module -reference bonsai2_top engine
# ---- Reset ------------------------------------------------------------------
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* rst
set_property -dict [list CONFIG.C_EXT_RESET_HIGH {0}] [get_bd_cells rst]
connect_bd_net [get_bd_pins $fclk_pin]      [get_bd_pins rst/slowest_sync_clk]
connect_bd_net [get_bd_pins ps/pl_resetn0]  [get_bd_pins rst/ext_reset_in]
connect_bd_net [get_bd_pins clk_wiz/locked] [get_bd_pins rst/dcm_locked]

# ---- Clock fan-out -----------------------------------------------------------
foreach clkpin {
    ps/maxihpm0_fpd_aclk
    ps/saxihpc0_fpd_aclk ps/saxihpc1_fpd_aclk
    ps/saxihp0_fpd_aclk ps/saxihp1_fpd_aclk ps/saxihp2_fpd_aclk ps/saxihp3_fpd_aclk
    engine/s_axi_aclk
} { connect_bd_net [get_bd_pins $fclk_pin] [get_bd_pins $clkpin] }

connect_bd_net [get_bd_pins rst/peripheral_aresetn] \
    [get_bd_pins engine/s_axi_aresetn]

# ---- Control path: one PS-visible engine cell -------------------------------
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* sc_ctrl
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells sc_ctrl]
connect_bd_net [get_bd_pins $fclk_pin]              [get_bd_pins sc_ctrl/aclk]
connect_bd_net [get_bd_pins rst/peripheral_aresetn] [get_bd_pins sc_ctrl/aresetn]
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins sc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_ctrl/M00_AXI] \
    [get_bd_intf_pins engine/S_AXI]

# ---- Native memory paths ----------------------------------------------------
# Preserve one physical DDR ingress per lockstep weight lane. Direct connections
# avoid six unnecessary one-client SmartConnects in the already logic-heavy root.
connect_bd_intf_net [get_bd_intf_pins engine/M_AXI_W0] \
    [get_bd_intf_pins ps/S_AXI_HP0_FPD]
connect_bd_intf_net [get_bd_intf_pins engine/M_AXI_W1] \
    [get_bd_intf_pins ps/S_AXI_HP1_FPD]
connect_bd_intf_net [get_bd_intf_pins engine/M_AXI_W2] \
    [get_bd_intf_pins ps/S_AXI_HP2_FPD]
connect_bd_intf_net [get_bd_intf_pins engine/M_AXI_W3] \
    [get_bd_intf_pins ps/S_AXI_HP3_FPD]
connect_bd_intf_net [get_bd_intf_pins engine/M_AXI_DMA] [get_bd_intf_pins ps/S_AXI_HPC0_FPD]
connect_bd_intf_net [get_bd_intf_pins engine/M_AXI_PLAN] [get_bd_intf_pins ps/S_AXI_HPC1_FPD]
set ctrl_segs [get_bd_addr_segs -quiet engine/S_AXI/Reg]
if {[llength $ctrl_segs] == 0} {set ctrl_segs [get_bd_addr_segs -quiet engine/S_AXI/*]}
if {[llength $ctrl_segs] != 1} {error "expected one control address segment"}
assign_bd_address -offset 0xA0000000 -range 4K $ctrl_segs
assign_bd_address
validate_bd_design
save_bd_design
make_wrapper -files [get_files [file normalize ./$proj/$proj.srcs/sources_1/bd/$bd/$bd.bd]] -top
set wrap [lindex [glob -nocomplain \
    [file normalize ./$proj/$proj.gen/sources_1/bd/$bd/hdl/${bd}_wrapper.v] \
    [file normalize ./$proj/$proj.srcs/sources_1/bd/$bd/hdl/${bd}_wrapper.v]] 0]
add_files -norecurse $wrap
update_compile_order -fileset sources_1
set_property top ${bd}_wrapper [current_fileset]

set fan_xdc $outdir/fan_en_b.xdc
set fh [open $fan_xdc w]
puts $fh {set_property PACKAGE_PIN A12 [get_ports fan_en_b]}
puts $fh {set_property IOSTANDARD LVCMOS33 [get_ports fan_en_b]}
puts $fh {set_property SLEW SLOW [get_ports fan_en_b]}
puts $fh {set_property DRIVE 4 [get_ports fan_en_b]}
close $fh
add_files -fileset constrs_1 -norecurse $fan_xdc

    launch_runs synth_1 -jobs 4
    wait_on_run synth_1
    if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {error "synthesis failed"}
    open_run synth_1
    write_checkpoint -force [file join $outdir synthesized.dcp]
    utilization synth
    close_design
    set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE AltSpreadLogic_high [get_runs impl_1]
    set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
    set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
    set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE Explore [get_runs impl_1]
    # Hooks run inside the existing implementation process. Absolute paths are
    # required because Vivado executes that process from its own run directory.
    set_property STEPS.PLACE_DESIGN.TCL.POST [early_timing_hook post_place] [get_runs impl_1]
    set_property STEPS.PHYS_OPT_DESIGN.TCL.POST [early_timing_hook post_phys_opt] [get_runs impl_1]
    launch_runs impl_1 -to_step route_design -jobs 4
    wait_on_run impl_1
    if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {error "implementation failed"}
    open_run impl_1
}
# Always preserve the complete routed netlist before report/API/signoff guards.
write_checkpoint -force [file join $outdir routed.dcp]
write_xdc -force [file join $outdir constraints.xdc]
report_clocks -file [file join $outdir clocks.rpt]
report_clock_networks -file [file join $outdir clock_networks.rpt]
report_exceptions -coverage -file [file join $outdir exceptions.rpt]
utilization routed
set clocks [get_clocks -quiet -filter {NAME =~ clk_out1*}]
if {[llength $clocks] != 1} {error "expected one generated fabric clock"}
set period [get_property PERIOD $clocks]
dict set metrics fabric_clock $clocks
dict set metrics fabric_period_ns $period
if {abs($period-1000.0/$fclk_mhz)>0.002} {error "fabric clock target mismatch"}
set checks [check_timing -return_string];textfile [file join $outdir check_timing.rpt] $checks
set failures {}
foreach key {no_clock unconstrained_internal_endpoints multiple_clock generated_clocks loops latch_loops} {
    set count [count_check $checks $key];dict set metrics checks.$key $count
    if {$count != 0} {lappend failures "$key=$count"}
}
report_route_status -file [file join $outdir route_status.rpt]
set routed [report_route_status -boolean_check ROUTED_FULLY];dict set metrics routed_fully $routed
if {!$routed} {lappend failures incomplete_route}
set summary [report_timing_summary -delay_type min_max -max_paths 20 -routable_nets -report_unconstrained -return_string]
textfile [file join $outdir timing_summary.rpt] $summary
foreach kind {setup hold} {
    set paths [get_timing_paths -quiet -$kind -max_paths 1]
    if {[llength $paths]!=1} {error "missing $kind path"}
    set slack [get_property SLACK [lindex $paths 0]];dict set metrics ${kind}_slack_ns $slack
    if {$slack<0} {lappend failures "$kind=$slack"}
    set failed [get_timing_paths -quiet -$kind -slack_lesser_than 0 -max_paths 100000 -unique_pins]
    dict set metrics ${kind}_failed_paths [llength $failed]
    if {[llength $failed]!=0} {lappend failures "${kind}_failed_paths=[llength $failed]"}
    report_timing -delay_type [expr {$kind eq "setup" ? "max":"min"}] -max_paths 100 -unique_pins -path_type full_clock_expanded \
        -file [file join $outdir ${kind}_paths.rpt]
}
# Parse setup, hold and pulse-width endpoint counts from the same summary.
set found 0
foreach line [split $summary \n] {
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
report_pulse_width -file [file join $outdir pulse_width.rpt]
report_drc -file [file join $outdir drc.rpt]
report_methodology -file [file join $outdir methodology.rpt]
foreach kind {drc methodology} {
    set f [open [file join $outdir ${kind}_violations.tsv] w];puts $f "name\tseverity\tdescription"
    set critical 0
    foreach item [get_${kind}_violations -quiet] {
        set name [get_property NAME $item];set severity [get_property SEVERITY $item]
        set description [string map [list "\n" " " "\r" " " "\t" " "] [get_property -quiet DESCRIPTION $item]]
        puts $f "$name\t$severity\t$description"
        # Generated PS/MMCM clocks produce the same known methodology warnings
        # as the production board flow; preserve and independently review them.
        set rule [lindex [split $name #] 0]
        if {$severity eq "Error" || ($severity eq "Critical Warning" && !($kind eq "methodology" && $rule in {TIMING-2 TIMING-4}))} {incr critical}
    }
    close $f;dict set metrics ${kind}_unexpected_critical $critical
    if {$critical!=0} {lappend failures "$kind critical=$critical"}
}
dict set metrics status [expr {[llength $failures] ? "FAIL":"PASS"}]
dict set metrics failures [join $failures {; }]
save_metrics
if {[llength $failures]} {error "board signoff failed: [join $failures {; }]"}
if {$intent eq "bitstream"} {
    write_bitstream -force [file join $outdir bonsai2-f${fclk_mhz}.bit]
    dict set metrics bitstream_generated 1
    save_metrics
}
puts "BONSAI2_BOARD_COMPLETE status=PASS frequency=$fclk_mhz intent=$intent"
