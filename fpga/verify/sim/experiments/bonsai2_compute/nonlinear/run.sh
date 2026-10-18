#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-nonlinear}"
mkdir -p "$work"
python3 "$repo/fpga/experiments/bonsai2_compute/nonlinear_coeffs.py" --check
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME --top-module bonsai2_nonlinear --Mdir "$work/obj" \
  -I"$repo/fpga/experiments/bonsai2_compute" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math" \
  "$repo/fpga/experiments/bonsai2_compute/nonlinear.v" \
  "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" "$here/tb.cpp" \
  > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_nonlinear.mk -j4 \
  CXX="${CXX:-clang++}" LINK="${CXX:-clang++}" > "$work/build.log" 2>&1 || {
    cat "$work/build.log" >&2; exit 1;
  }
"$work/obj/Vbonsai2_nonlinear" | tee "$work/results.log"
