#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-five-tps/memory/native-stalls}"
mkdir -p "$work"
python3 "$here/native_wrap.py" "$repo/fpga/experiments/bonsai2_compute/memory.v" "$work/sim.sv"
flags=(-pthread)
if [[ "$(uname -s)" == Darwin ]]; then flags+=(-Wl,-U,__Z15vl_time_stamp64v,-U,__Z13sc_time_stampv); fi
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-PINCONNECTEMPTY \
 --top-module bonsai2_local_stream_sim --Mdir "$work/obj" -CFLAGS "-std=c++17 -O2" -LDFLAGS "${flags[*]}" \
 "$work/sim.sv" "$here/tb.cpp" "$repo/fpga/experiments/bonsai2_compute/memory.v" "$repo/fpga/experiments/bonsai2_compute/local_stream.sv" \
 "$repo/fpga/experiments/bonsai2_bounded/scratch.v" "$repo/fpga/rtl/engine/arenas.v" > "$work/verilate.log" 2>&1
make -C "$work/obj" -f Vbonsai2_local_stream_sim.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1
"$work/obj/Vbonsai2_local_stream_sim" | tee "$work/results.jsonl"
