#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"
  mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-norm.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
"${VERILATOR:-verilator}" --cc --exe --build -j 4 -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-PINCONNECTEMPTY \
  --Mdir "$work/obj" --top-module bonsai2_norm -GEXTENDED_NORM="${EXTENDED_NORM:-0}" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math" \
  "${BONSAI2_NORM_TEST_SOURCE:-$here/tb.cpp}" \
  "$repo/fpga/experiments/bonsai2_compute/norm.v" \
  "$repo/fpga/rtl/vector/rms_reduce4.v" \
  "$repo/fpga/rtl/vector/rms_inverse.v" \
  "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_norm" | tee "$work/results.log"
