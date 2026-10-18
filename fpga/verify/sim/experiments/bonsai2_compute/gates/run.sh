#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-gates}"
mkdir -p "$work"
python3 "$repo/fpga/experiments/bonsai2_compute/nonlinear_coeffs.py" --check
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM \
  --top-module bonsai2_gates --Mdir "$work/obj" \
  -I"$repo/fpga/experiments/bonsai2_compute" -I"$repo/fpga/rtl/lib" -I"$repo/fpga/rtl/attention" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math" \
  "$repo/fpga/experiments/bonsai2_compute/gates.v" "$repo/fpga/experiments/bonsai2_compute/nonlinear.v" \
  "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" "$repo/fpga/rtl/lib/exp.v" \
  "$repo/fpga/rtl/lib/interp.v" "$repo/fpga/rtl/lib/cvt.v" "$here/tb.cpp" \
  > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_gates.mk -j4 \
  CXX="${CXX:-clang++}" LINK="${CXX:-clang++}" > "$work/build.log" 2>&1 || {
    cat "$work/build.log" >&2; exit 1;
  }
"$work/obj/Vbonsai2_gates" "$@" | tee "$work/results.log"
