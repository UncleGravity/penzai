#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-five-tps/gdn-stream/live}"
if [[ $# != 1 ]]; then echo "usage: $0 REAL16_VECTORS.hex" >&2; exit 2; fi
mkdir -p "$work"
flags=(-pthread)
if [[ "$(uname -s)" == Darwin ]]; then flags+=(-Wl,-U,__Z15vl_time_stamp64v,-U,__Z13sc_time_stampv); fi
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY -Wno-UNUSEDSIGNAL \
 -GELASTIC="${ELASTIC:-1}" --top-module bonsai2_gdn_stream_sim --Mdir "$work/obj" -LDFLAGS "${flags[*]}" \
 -CFLAGS "-std=c++17 -O2 -DGDN_ELASTIC_LINKS=${ELASTIC:-1} -ffp-contract=off -fno-fast-math -I$repo/host/engine/experimental" \
 "$here/sim.sv" "$here/tb.cpp" "$repo/host/engine/experimental/bonsai2_packed.cpp" \
 "$repo/fpga/experiments/bonsai2_compute/gdn_stream_service.sv" "$repo/fpga/experiments/bonsai2_compute/gdn_tile.v" \
 "$repo/fpga/experiments/bonsai2_compute/state_f16.v" "$repo/fpga/rtl/vector/f32_to_f16.v" "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" \
 "$repo/fpga/experiments/bonsai2_compute/memory.v" "$repo/fpga/experiments/bonsai2_compute/local_stream.sv" \
 "$repo/fpga/experiments/bonsai2_bounded/scratch.v" "$repo/fpga/rtl/engine/arenas.v" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_gdn_stream_sim.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_gdn_stream_sim" "$1" | tee "$work/results.log"
