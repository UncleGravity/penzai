#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-elementwise}"
mkdir -p "$work"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
 -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
 -I"$repo/fpga/rtl/lib" -I"$repo/fpga/experiments/bonsai2_compute" \
 --top-module bonsai2_elementwise --Mdir "$work/obj" -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math" \
 "$repo/fpga/experiments/bonsai2_compute/elementwise.v" "$repo/fpga/experiments/bonsai2_compute/nonlinear.v" \
 "$repo/fpga/rtl/vector/swiglu.v" "$repo/fpga/rtl/lib/fadd.v" "$repo/fpga/rtl/lib/fmul.v" "$here/tb.cpp" \
 > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_elementwise.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_elementwise" "$@" | tee "$work/results.log"
