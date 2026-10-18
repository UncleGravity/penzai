#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"; mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-gdn-tile.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
  -I"$repo/host/engine/experimental" "$here/vectors.cpp" -o "$work/vectors"
"$work/vectors" "$work/vectors.hex" | tee "$work/numeric.json"
for lanes in 4 8; do
  "${VERILATOR:-verilator}" --cc --exe --build -j 4 -Wall -Wno-fatal \
    -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL \
    --Mdir "$work/obj$lanes" --top-module bonsai2_gdn_tile -GLANES="$lanes" \
    -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -DTEST_LANES=$lanes" \
    "$here/tb.cpp" "$repo/fpga/experiments/bonsai2_compute/gdn_tile.v" \
    "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" \
    > "$work/build$lanes.log" 2>&1 || { cat "$work/build$lanes.log" >&2; exit 1; }
  "$work/obj$lanes/Vbonsai2_gdn_tile" "$work/vectors.hex" | tee "$work/results$lanes.log"
done
