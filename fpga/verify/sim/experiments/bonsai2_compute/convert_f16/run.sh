#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-convert-f16}"
mkdir -p "$work"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL --top-module bonsai2_convert_f16 --Mdir "$work/obj" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -I$repo/host/engine/experimental" \
  "$repo/fpga/experiments/bonsai2_compute/convert_f16.v" \
  "$repo/fpga/experiments/bonsai2_compute/state_f16.v" \
  "$repo/fpga/rtl/vector/f32_to_f16.v" \
  "$repo/host/engine/experimental/bonsai2_packed.cpp" "$here/tb.cpp" \
  > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_convert_f16.mk -j4 \
  CXX="${CXX:-clang++}" LINK="${CXX:-clang++}" > "$work/build.log" 2>&1 || {
    cat "$work/build.log" >&2; exit 1;
  }
"$work/obj/Vbonsai2_convert_f16" | tee "$work/results.log"
