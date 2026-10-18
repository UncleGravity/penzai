#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"
  mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-projection.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
"${CXX:-clang++}" -std=c++17 -O2 "$here/vectors.cpp" -o "$work/vectors"
"$work/vectors" "$work"
"${VERILATOR:-verilator}" --binary --timing --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
  -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY -Wno-BLKSEQ \
  --Mdir "$work/obj" --top-module bonsai2_projection_tb \
  "$here/tb.sv" "$repo/fpga/experiments/bonsai2_compute/projection.v" \
  "$repo/fpga/rtl/projection/engine.v" "$repo/fpga/rtl/projection/emit_stream.v" \
  "$repo/fpga/rtl/projection/gemm.v" "$repo/fpga/rtl/projection/digit_accum.v" \
  "$repo/fpga/rtl/projection/dot4.v" "$repo/fpga/rtl/projection/ternary_select.v" \
  "$repo/fpga/rtl/lib/fma.v" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_projection_tb" +vectors="$work" | tee "$work/results.log"
