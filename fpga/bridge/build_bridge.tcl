# build_bridge.tcl - Physical KR260 Vivado bitstream for the GF180 Profile-2 Rev 3 ASIC bridge.
# Exposes axi_asic_bridge at PS AXI-Lite base 0xA0010000 running at 100 MHz (QUARTER_CYCLES=1 -> 25 MHz link)
# and exports all 54 physical motherboard LVCMOS33 pins constrained by kr260_asic_bridge.xdc.

set max_threads [expr {[info exists ::env(VIVADO_THREADS)] && $::env(VIVADO_THREADS) ne "" ? int($::env(VIVADO_THREADS)) : 16}]
set max_jobs    [expr {[info exists ::env(VIVADO_JOBS)] && $::env(VIVADO_JOBS) ne "" ? int($::env(VIVADO_JOBS)) : 8}]
if {$max_threads > 32} { set max_threads 32 }
if {$max_jobs > 16}    { set max_jobs 16 }
set_param general.maxThreads $max_threads
puts "==> Vivado bridge build: maxThreads=[get_param general.maxThreads] jobs=$max_jobs"

set variant      [expr {$argc >= 1 ? [lindex $argv 0] : "f100"}]
set build_mode   [expr {$argc >= 2 ? [lindex $argv 1] : "clean"}]
set run_id       [expr {$argc >= 3 ? [lindex $argv 2] : "manual-bridge-$variant"}]
set build_intent [expr {$argc >= 7 ? [lindex $argv 6] : "bitstream"}]

if {$build_intent ni {route bitstream route-only}} {error "Expected route or bitstream"}
if {$variant ne "f100"} {
    error "invalid variant '$variant'; reviewed clock profile requires f100"
}

set fclk_mhz 100
set script_dir [file dirname [file normalize [info script]]]
# build.sh stages a flat rtl/ on the VM. Direct Vivado runs use sibling checkouts.
if {[file isfile [file join $script_dir build.bat]]} {
    set local_rtl [file join $script_dir rtl]
    set waferspace_rtl $local_rtl
    set metrics [file join $script_dir metrics.tcl]
} else {
    set local_rtl $script_dir
    set waferspace_rtl [file normalize [file join $script_dir ../../../waferspace/hardware/targets/kr260-host/rtl]]
    set metrics [file join $script_dir ../build/metrics.tcl]
}
if {$build_mode ne "clean"} {error "The physical bridge requires a clean build"}
source $metrics

set bit_name   "penzai-asic-bridge-$variant"
set proj       "penzai_bridge_$variant"
set part       xck26-sfvc784-2LV-c
set board      xilinx.com:kr260_som:part0:1.1
set outdir     [file normalize [file join ./out/runs $run_id]]

if {[file exists $outdir]} { error "Use a fresh run id: $run_id" }
file mkdir $outdir
::penzai_analysis::init $outdir [dict create run_id $run_id variant $variant target asic-bridge \
    build_intent $build_intent build_mode $build_mode git_commit [lindex $argv 3] \
    git_dirty [lindex $argv 4] source_sha256 [lindex $argv 5]]

# A short project path keeps the generated BD and IP paths within Windows limits.
set project_dir [file join [pwd] project [format %08x [zlib crc32 $run_id]]]
create_project $proj $project_dir -part $part
set_property board_part $board [current_project]
set_property target_language Verilog [current_project]

set_property verilog_define {HOST_PHASE_SWEEP HOST_DELAYED_CLOCK HOST_DUTY_CLOCK} [current_fileset]
add_files -norecurse [list \
    [file join $local_rtl axi_asic_bridge.sv] \
    [file join $local_rtl kr260_asic_bridge_top.v] \
    [file join $waferspace_rtl kr260_sample_clock.sv] \
    [file join $waferspace_rtl stream_link_host.sv] \
]
add_files -fileset constrs_1 -norecurse [file join $script_dir kr260_asic_bridge.xdc]
update_compile_order -fileset sources_1

create_bd_design design_1
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset 1} [get_bd_cells ps]
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__SRCSEL {IOPLL} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $fclk_mhz \
] [get_bd_cells ps]

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* rst_ps
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins rst_ps/slowest_sync_clk]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins rst_ps/ext_reset_in]

create_bd_cell -type module -reference kr260_asic_bridge_top bridge
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* sc_ctrl
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells sc_ctrl]

connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins ps/maxihpm0_fpd_aclk] [get_bd_pins sc_ctrl/aclk] [get_bd_pins bridge/aclk]
connect_bd_net [get_bd_pins rst_ps/peripheral_aresetn] [get_bd_pins sc_ctrl/aresetn] [get_bd_pins bridge/aresetn]
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins sc_ctrl/S00_AXI]
set slave [get_bd_intf_pins -of_objects [get_bd_cells bridge] -filter {MODE == Slave}]
if {[llength $slave] != 1} {error "Bridge AXI-Lite inference failed: $slave"}
connect_bd_intf_net [get_bd_intf_pins sc_ctrl/M00_AXI] $slave

# Export all 54 physical KR260 -> motherboard ASIC pins as top-level BD ports matching kr260_asic_bridge.xdc
foreach port_name {
    h2c_data h2c_valid h2c_ready
    c2h_data c2h_valid c2h_ready
    link_clk reset_n
    if_enable if_power_good_n
    spi_cs_n spi_sclk spi_mosi spi_miso
    irq c2h_clk
} {
    make_bd_pins_external [get_bd_pins bridge/$port_name]
    set_property name $port_name [get_bd_ports ${port_name}_0]
}

assign_bd_address -offset 0xA0010000 -range 0x10000 -target_address_space [get_bd_addr_spaces ps/Data] [get_bd_addr_segs -of_objects $slave]
validate_bd_design
# Reset polarity is inferred from the connected PS output and is read-only.
if {[get_property CONFIG.C_EXT_RESET_HIGH [get_bd_cells rst_ps]] ni {0 false FALSE}} {
    error "PS pl_resetn0 requires an active-low reset controller"
}
save_bd_design

add_files -norecurse [make_wrapper -files [get_files design_1.bd] -top]
set_property top design_1_wrapper [current_fileset]

launch_runs synth_1 -jobs $max_jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} { error "bridge synthesis failed" }

launch_runs impl_1 -to_step route_design -jobs $max_jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { error "bridge implementation failed" }

open_run impl_1
write_checkpoint -force "$outdir/routed.dcp"
config_timing_analysis -disable_flight_delays false -ignore_io_paths false
report_clocks -file "$outdir/clocks.rpt"
report_route_status -file "$outdir/route.rpt"
report_drc -file "$outdir/drc.rpt"
report_datasheet -show_all_corners -sort_by port -file "$outdir/datasheet.rpt"
report_timing_summary -delay_type min_max -report_unconstrained -file "$outdir/timing_summary.rpt"
report_utilization -file "$outdir/utilization.rpt"
report_io -file "$outdir/io.rpt"
write_ibis -force "$outdir/host.ibs"

source [file join $script_dir bridge_timing.tcl]

if {$build_intent eq "bitstream"} {
    # The XSA exporter looks for the bitstream in the implementation run.
    set run_bit [file join [get_property DIRECTORY [get_runs impl_1]] design_1_wrapper.bit]
    write_bitstream -force $run_bit
    file copy -force $run_bit "$outdir/$bit_name.bit"
    write_hw_platform -fixed -include_bit -force -file "$outdir/$bit_name.xsa"
    puts "==> Built physical ASIC bridge bitstream: $outdir/$bit_name.bit"
} else {
    puts "==> Bridge route-only complete: $outdir/routed.dcp"
}
::penzai_analysis::manifest_set status vivado_pass
