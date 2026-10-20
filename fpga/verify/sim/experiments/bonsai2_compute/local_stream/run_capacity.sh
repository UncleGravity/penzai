#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-five-tps/memory/capacity}"
mkdir -p "$work"
flags=(-pthread)
if [[ "$(uname -s)" == Darwin ]]; then flags+=(-Wl,-U,__Z15vl_time_stamp64v,-U,__Z13sc_time_stampv); fi
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-PINCONNECTEMPTY \
 --top-module bonsai2_local_span --Mdir "$work/obj" -CFLAGS "-std=c++17 -O2" -LDFLAGS "${flags[*]}" \
 "$repo/fpga/experiments/bonsai2_compute/local_stream.sv" "$here/capacity.cpp" > "$work/verilate.log" 2>&1
make -C "$work/obj" -f Vbonsai2_local_span.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1
"$work/obj/Vbonsai2_local_span" | tee "$work/results.jsonl"
