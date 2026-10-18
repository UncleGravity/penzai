#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"; mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-gdn.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
  -I"$repo/host/engine/experimental" "$here/vectors.cpp" -o "$work/vectors"
"$work/vectors" "$work/vectors.hex" | tee "$work/numeric.json"
"${VERILATOR:-verilator}" --cc --exe --build -j 4 -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL \
  --Mdir "$work/obj" --top-module bonsai2_gdn_row \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math" \
  "$here/tb.cpp" "$repo/fpga/experiments/bonsai2_compute/gdn_row.v" \
  "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_gdn_row" "$work/vectors.hex" | tee "$work/results.log"
