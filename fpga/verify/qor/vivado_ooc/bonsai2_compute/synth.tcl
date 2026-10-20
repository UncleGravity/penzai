# Synthesis only. No optimization/place/route/bitstream commands are executed.
if {$argc != 4} { error "usage: synth.tcl <source_root> <out_dir> <targets_csv> <period_ns>" }
set source_root [file normalize [lindex $argv 0]]
set out_root [file normalize [lindex $argv 1]]
set targets [split [lindex $argv 2] ,]
set period [lindex $argv 3]
set part xck26-sfvc784-2LV-c
set_param general.maxThreads 4
file mkdir $out_root
set tops [dict create norm bonsai2_norm fwht bonsai2_fwht512 pack bonsai2_pack \
    projection bonsai2_projection compute bonsai2_compute adapter bonsai2_scratch_adapter \
    arenas resident_arenas scratch_memory bonsai2_scratch_memory \
    fwht_tile bonsai2_fwht512_tile adapter_fast bonsai2_scratch_adapter_fast \
    compute_tile bonsai2_compute scratch_memory_fast bonsai2_scratch_memory \
    gdn_stream bonsai2_gdn_stream_service memory_stream bonsai2_memory vector bonsai2_vector_service \
    plan bonsai2_plan_executor mailbox bonsai2_command_mailbox]

proc report_value {report label} {
    set pattern [format {\|[[:space:]]*%s[[:space:]]*\|[[:space:]]*([0-9.]+)[[:space:]]*\|} $label]
    if {[regexp -- $pattern $report -> value]} { return $value }
    return n/a
}
set manifest [open [file join $source_root ooc_sources.f] r]
set source_lines [split [read $manifest] "\n"]
close $manifest
set summary [open [file join $out_root summary.tsv] w]
puts $summary "target\ttop\tpart\tvivado_version\tclock_target_ns\tlut\tff\tdsp\tbram36\tbram18\turam\tblackboxes\tports\twall_seconds"
flush $summary
foreach target $targets {
    if {![dict exists $tops $target]} { error "unknown measurement target: $target" }
    set top [dict get $tops $target]
    set out_dir [file join $out_root $target]
    file mkdir $out_dir
    set began [clock seconds]
    create_project -in_memory -part $part
    # Match production synthesis: the portable dot4 branch exists only for
    # vendor-independent simulation and would otherwise map its DSP ALU
    # behavior into LUTs. Keep this define for every target, including fast
    # scratch variants, so aggregate measurements cannot silently diverge.
    set defines {PENZAI_XILINX_DSP48E2}
    if {$target eq "scratch_memory_fast"} {
        lappend defines BONSAI2_FAST_SCRATCH
    }
    set_property verilog_define $defines [current_fileset]
    set_property include_dirs [list [file join $source_root fpga rtl lib] \
        [file join $source_root fpga rtl vector] [file join $source_root fpga rtl attention] \
        [file join $source_root fpga experiments bonsai2_compute]] [current_fileset]
    foreach raw $source_lines {
        set source [string trim $raw]
        if {$source eq "" || [string index $source 0] eq "#"} { continue }
        set path [file join $source_root $source]
        if {![file exists $path]} { error "missing frozen source: $path" }
        if {[file extension $path] ne ".vh"} { read_verilog -sv $path }
    }
    set xdc [open [file join $out_dir clock.xdc] w]
    puts $xdc "create_clock -name clk -period $period \[get_ports clk\]"
    close $xdc
    read_xdc [file join $out_dir clock.xdc]
    puts "MEASUREMENT_START target=$target top=$top"
    set synthesis [list synth_design -mode out_of_context -part $part -top $top -flatten_hierarchy rebuilt]
    if {$target eq "compute_tile"} { lappend synthesis -generic FWHT_TILE=1 }
    if {$target eq "memory_stream"} { lappend synthesis -generic {NATIVE_Q8=1 LOCAL_STREAM=1} }
    {*}$synthesis
    report_utilization -file [file join $out_dir utilization.rpt]
    report_utilization -hierarchical -file [file join $out_dir utilization_hier.rpt]
    report_timing_summary -max_paths 10 -file [file join $out_dir synthesis_timing.rpt]
    write_checkpoint -force [file join $out_dir synthesized.dcp]
    set primitives [dict create]
    foreach cell [get_cells -hierarchical -filter {IS_PRIMITIVE == 1}] {
        dict incr primitives [get_property REF_NAME $cell]
    }
    set counts [open [file join $out_dir primitive_counts.tsv] w]
    puts $counts "primitive\tcount"
    foreach name [lsort [dict keys $primitives]] { puts $counts "$name\t[dict get $primitives $name]" }
    close $counts
    if {$target in {projection compute compute_tile}} {
        set dot_dsps [get_cells -quiet -hierarchical -filter \
            {IS_PRIMITIVE == 1 && REF_NAME == DSP48E2 && NAME =~ *u_dot*}]
        if {[llength $dot_dsps] != 512} {
            error "projection mapping contract failed: expected 512 FOUR12 DSPs, found [llength $dot_dsps]"
        }
    }
    set blackboxes [llength [get_cells -quiet -hierarchical -filter {IS_BLACKBOX == 1}]]
    set util [report_utilization -return_string]
    set fields [list $target $top $part [version -short] $period \
        [report_value $util {CLB LUTs\*?}] [report_value $util {Register as Flip Flop}] \
        [report_value $util {DSPs}] [report_value $util {RAMB36/FIFO\*?}] \
        [report_value $util {RAMB18}] [report_value $util {URAM}] \
        $blackboxes [llength [get_ports]] [expr {[clock seconds]-$began}]]
    if {[lsearch -exact $fields n/a] != -1} {
        error "resource utilization parser missed a field for $target; inspect utilization.rpt"
    }
    puts $summary [join $fields "\t"]
    flush $summary
    set metadata [open [file join $out_dir contract.txt] w]
    puts $metadata "stage=synthesis_only\ntarget=$target\ntop=$top\npart=$part\nvivado_version=[version -short]\nclock_target_ns=$period"
    puts $metadata "verilog_defines=$defines"
    puts $metadata "All top input/output ports remain externally observable; no OOC port buffers. Synthesis can prune unused internal logic and constant address bits."
    puts $metadata "scratch_memory intentionally ties NewKV inactive and exposes restricted raw/Q8 addresses; arenas measures every native port separately."
    puts $metadata "Timing is estimated synthesis timing, not routed Fmax. Counts exclude the production shell, AXI, PS and model-level hardware not instantiated here."
    puts $metadata "Only create_clock is constrained; no I/O delays are applied. Command-to-native and native-response-to-host combinational boundary paths are not qualified by these timing reports."
    close $metadata
    if {$blackboxes != 0} { error "unexpected blackboxes in $target" }
    puts "MEASUREMENT_COMPLETE [join $fields { }]"
    close_project
}
close $summary
