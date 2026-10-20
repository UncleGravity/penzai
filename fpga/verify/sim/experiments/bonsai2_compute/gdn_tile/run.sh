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
for rows in 8 16; do
  "${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math -DGDN_VECTOR_ROWS="$rows" \
    -I"$repo/host/engine/experimental" "$here/vectors.cpp" -o "$work/vectors$rows"
  "$work/vectors$rows" "$work/vectors$rows.hex" | tee "$work/numeric$rows.json"
done
for shape in 4:1 8:1 4:2 8:2; do
  lanes="${shape%:*}"; contexts="${shape#*:}"; name="${lanes}x${contexts}"
  rows=8; if (( lanes * contexts > 8 )); then rows=16; fi
  "${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
    -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL \
    --Mdir "$work/obj$name" --top-module bonsai2_gdn_tile_sim --prefix Vbonsai2_gdn_tile \
    -GLANES="$lanes" -GCONTEXTS="$contexts" \
    -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -DTEST_LANES=$lanes -DTEST_CONTEXTS=$contexts -DGDN_VECTOR_ROWS=$rows -DTEST_PIPELINE_PROBE" \
    "$here/tb.cpp" "$here/sim.sv" "$repo/fpga/experiments/bonsai2_compute/gdn_tile.v" \
    "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" \
    > "$work/verilate$name.log" 2>&1 || { cat "$work/verilate$name.log" >&2; exit 1; }
  make -C "$work/obj$name" -f Vbonsai2_gdn_tile.mk -j4 CXX="${CXX:-c++}" LINK="${CXX:-c++}" \
    > "$work/build$name.log" 2>&1 || { cat "$work/build$name.log" >&2; exit 1; }
  "$work/obj$name/Vbonsai2_gdn_tile" "$work/vectors$rows.hex" | tee "$work/results$name.log"
done
