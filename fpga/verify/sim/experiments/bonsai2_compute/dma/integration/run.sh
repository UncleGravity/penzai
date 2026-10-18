#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-dma/integration}"
mkdir -p "$work"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
 -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY -Wno-UNUSEDSIGNAL \
 --top-module bonsai2_dma_sim --Mdir "$work/obj" -CFLAGS "-std=c++17 -O2" \
 "$here/../dma_sim.sv" "$repo/fpga/experiments/bonsai2_compute/dma.v" \
 "$repo/fpga/rtl/io/axi_read128.v" "$repo/fpga/rtl/io/axi_write128.v" \
 "$repo/fpga/experiments/bonsai2_bounded/scratch.v" "$repo/fpga/rtl/engine/arenas.v" \
 "$repo/fpga/verify/qor/vivado_ooc/bonsai2_compute/scratch_memory.sv" \
 "$here/tb.cpp" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_dma_sim.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_dma_sim" | tee "$work/results.log"
