#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-five-tps/system-overlap/live}"
mkdir -p "$work"
python3 "$here/wrap.py" "$repo/fpga/experiments/bonsai2_compute/system.sv" "$work/sim.sv"
sources=();while IFS= read -r source; do sources+=("$repo/$source"); done < "$here/../system/sources.f"
flags=(-pthread);if [[ "$(uname -s)" == Darwin ]]; then flags+=(-Wl,-U,__Z15vl_time_stamp64v,-U,__Z13sc_time_stampv); fi
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PROCASSINIT \
 -I"$repo/fpga/rtl/lib" -I"$repo/fpga/rtl/vector" -I"$repo/fpga/rtl/attention" -I"$repo/fpga/experiments/bonsai2_compute" \
 --top-module bonsai2_system_overlap_sim --Mdir "$work/obj" -LDFLAGS "${flags[*]}" \
 -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -I$repo/host/engine/experimental" \
 "$work/sim.sv" "${sources[@]}" "$here/tb.cpp" "$repo/host/engine/experimental/bonsai2_packed.cpp" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_system_overlap_sim.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_system_overlap_sim" "$1" | tee "$work/results.log"
