# Export an immutable routed checkpoint; never run synthesis or implementation.
proc read_tsv {path {header "key\tvalue"}} {
    set fh [open $path r]
    if {[gets $fh] ne $header} { close $fh; error "bad metadata header: $path" }
    set result [dict create]
    while {[gets $fh line] >= 0} {
        set fields [split $line "\t"]
        if {[llength $fields] != 2 || [dict exists $result [lindex $fields 0]]} {
            close $fh
            error "invalid or duplicate metadata row in $path"
        }
        dict set result [lindex $fields 0] [lindex $fields 1]
    }
    close $fh
    return $result
}
proc sha256_file {path} {
    if {[string first "'" $path] >= 0} { error "unsupported hash path" }
    return [string trim [exec powershell.exe -NoProfile -NonInteractive -Command \
        "\$ProgressPreference='SilentlyContinue'; (Get-FileHash -Algorithm SHA256 -LiteralPath '$path').Hash.ToLowerInvariant()"]]
}
proc require_hash {path expected} {
    if {![regexp {^[0-9a-f]{64}$} $expected] || [sha256_file $path] ne $expected} {
        error "SHA256 mismatch: $path"
    }
}
set metadata [read_tsv export_metadata.tsv]
foreach name {manifest driver_status metrics} {
    require_hash parent_$name.tsv [dict get $metadata parent_${name}_sha256]
}
set parent [read_tsv parent_manifest.tsv]
set driver [read_tsv parent_driver_status.tsv]
foreach {key value} {variant f225 build_mode clean incremental_active 0 build_intent route-only status vivado_pass} {
    if {[dict get $parent $key] ne $value} { error "parent must have $key=$value" }
}
if {[dict get $driver driver_exit_code] ne "0" || [dict get $driver host_status] ne "complete_route_only"} {
    error "parent route-only driver did not succeed"
}
if {[dict get $metadata parent_run_id] ne [dict get $parent run_id] ||
    [dict get $metadata run_id] eq [dict get $parent run_id] ||
    [dict get $metadata build_intent] ne "bitstream-export" ||
    [dict get $metadata parent_source_sha256] ne [dict get $parent source_sha256]} {
    error "inconsistent export provenance"
}
require_hash source_files.tsv [dict get $parent source_sha256]
require_hash export_source_files.tsv [dict get $metadata export_source_sha256]
set source_files [read_tsv source_files.tsv "path\tsha256"]
require_hash metrics.tcl [dict get $source_files metrics.tcl]
set export_files [read_tsv export_source_files.tsv "path\tsha256"]
foreach name {export_routed.sh export_routed.bat export_routed.tcl metrics.tcl} {
    require_hash $name [dict get $export_files $name]
}
set checkpoint [dict get $metadata parent_checkpoint]
require_hash $checkpoint [dict get $metadata parent_checkpoint_sha256]
if {[version -short] ne [dict get $parent vivado_version]} { error "Vivado version differs from routed parent" }
set_param general.maxThreads 8
source metrics.tcl
set metadata [dict merge $parent $metadata]
dict set metadata parent_build_directory [dict get $parent build_directory]
dict set metadata build_directory [pwd]
::penzai_analysis::init [pwd] $metadata
open_checkpoint $checkpoint
::penzai_analysis::collect_routed 1
write_bitstream -force [file join [pwd] penzai-f225.bit]
if {![file exists penzai-f225.bit] || [file size penzai-f225.bit] == 0} { error "bitstream was not produced" }
require_hash $checkpoint [dict get $metadata parent_checkpoint_sha256]
::penzai_analysis::finalize vivado_pass
puts "==> Exported passing routed checkpoint to [pwd]/penzai-f225.bit"
