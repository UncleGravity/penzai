#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-five-tps/memory/arbitration}"
flags=(-pthread)
if [[ "$(uname -s)" == Darwin ]]; then flags+=(-Wl,-U,__Z15vl_time_stamp64v,-U,__Z13sc_time_stampv); fi
for mode in 0 1; do
    mkdir -p "$work/$mode"
    "${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-PINCONNECTEMPTY \
        --top-module bonsai2_memory -GNATIVE_Q8=1 -GLOCAL_STREAM="$mode" --Mdir "$work/$mode/obj" \
        -CFLAGS "-std=c++17 -O2 -DLOCAL_STREAM=$mode" -LDFLAGS "${flags[*]}" \
        "$here/tb.cpp" "$repo/fpga/experiments/bonsai2_compute/memory.v" \
        "$repo/fpga/experiments/bonsai2_compute/local_stream.sv" \
        "$repo/fpga/experiments/bonsai2_bounded/scratch.v" "$repo/fpga/rtl/engine/arenas.v" \
        > "$work/$mode/verilate.log" 2>&1
    make -C "$work/$mode/obj" -f Vbonsai2_memory.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/$mode/build.log" 2>&1
    "$work/$mode/obj/Vbonsai2_memory" | tee "$work/$mode/results.jsonl"
done
