#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-embedding}"
mkdir -p "$work"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM \
  --top-module bonsai2_embedding --Mdir "$work/obj" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math" \
  "$repo/fpga/experiments/bonsai2_compute/embedding.v" "$repo/fpga/rtl/vector/embedding_decode.v" \
  "$repo/fpga/rtl/lib/cvt.v" "$here/tb.cpp" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_embedding.mk -j4 CXX="${CXX:-clang++}" LINK="${CXX:-clang++}" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_embedding" "$@" | tee "$work/results.log"
