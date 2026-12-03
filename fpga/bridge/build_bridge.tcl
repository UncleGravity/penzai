# build_bridge.tcl - minimal KR260 Vivado bitstream for the GF180 Profile-2 Rev 2 ASIC bridge.
# Exposes axi_asic_bridge at PS AXI-Lite base 0xA0010000 running at 100 MHz (or requested f<MHz>).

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

if {![regexp {^f([0-9]+)$} $variant -> fclk_mhz]} {
    error "invalid variant '$variant'; expected f<MHz>, e.g. f100"
}

set bit_name   "penzai-asic-bridge-$variant"
set proj       "penzai_bridge_$variant"
set part       xck26-sfvc784-2LV-c
set board      xilinx.com:kr260_som:part0:1.1
set outdir     [file normalize [file join ./out/runs $run_id]]

file delete -force $outdir [file normalize ./$proj]
file mkdir $outdir

create_project $proj [file normalize ./$proj] -part $part -force
catch {set_property board_part $board [current_project]}
set_property target_language Verilog [current_project]

add_files -norecurse [glob -directory [file normalize ./rtl] *.sv *.v]
update_compile_order -fileset sources_1

create_bd_design design_1
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset 1} [get_bd_cells ps]
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $fclk_mhz \
] [get_bd_cells ps]

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* rst_ps
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins rst_ps/slowest_sync_clk]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins rst_ps/ext_reset_in]

create_bd_cell -type module -reference axi_asic_bridge bridge
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* sc_ctrl
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells sc_ctrl]

connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins ps/maxihpm0_fpd_aclk] [get_bd_pins sc_ctrl/aclk] [get_bd_pins bridge/aclk]
connect_bd_net [get_bd_pins rst_ps/peripheral_aresetn] [get_bd_pins sc_ctrl/aresetn] [get_bd_pins bridge/aresetn]
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins sc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_ctrl/M00_AXI] [get_bd_intf_pins bridge/s_axi]

assign_bd_address -offset 0xA0010000 -range 0x10000 -target_address_space [get_bd_addr_spaces ps/Data] [get_bd_addr_segs bridge/s_axi/reg0]
validate_bd_design
save_bd_design

make_wrapper -files [get_files design_1.bd] -top
add_files -norecurse [file join [file normalize ./$proj] "${proj}.gen/sources_1/bd/design_1/hdl/design_1_wrapper.v"]
set_property top design_1_wrapper [current_fileset]

launch_runs synth_1 -jobs $max_jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} { error "bridge synthesis failed" }

launch_runs impl_1 -to_step route_design -jobs $max_jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { error "bridge implementation failed" }

open_run impl_1
report_timing_summary -file "$outdir/timing_summary.rpt"
report_utilization -file "$outdir/utilization.rpt"

if {$build_intent eq "bitstream"} {
    write_bitstream -force "$outdir/$bit_name.bit"
    puts "==> Built ASIC bridge bitstream: $outdir/$bit_name.bit"
} else {
    write_checkpoint -force "$outdir/routed.dcp"
    puts "==> Bridge route-only complete: $outdir/routed.dcp"
}
