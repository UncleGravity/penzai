#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-attention}"
mkdir -p "$work"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM \
  --top-module bonsai2_attention --Mdir "$work/obj" \
  -I"$repo/fpga/rtl" -I"$repo/fpga/rtl/lib" -I"$repo/fpga/rtl/attention" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math" \
  "$repo/fpga/experiments/bonsai2_compute/attention.v" \
  "$repo/fpga/experiments/bonsai2_compute/attention256.v" \
  "$repo/fpga/rtl/attention/flash_kernel.v" "$repo/fpga/rtl/attention/fp_dot.v" \
  "$repo/fpga/rtl/attention/fp_axpy8.v" "$repo/fpga/rtl/attention/flash_softmax.v" \
  "$repo/fpga/rtl/lib/exp.v" "$repo/fpga/rtl/lib/interp.v" "$repo/fpga/rtl/lib/fadd.v" \
  "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/cvt.v" "$repo/fpga/rtl/lib/reduce.v" \
  "$repo/fpga/rtl/lib/reduce32_folded.v" \
  "$repo/fpga/rtl/lib/recip.v" "$here/tb.cpp" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_attention.mk -j4 CXX="${CXX:-clang++}" LINK="${CXX:-clang++}" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_attention" "$@" | tee "$work/results.log"
