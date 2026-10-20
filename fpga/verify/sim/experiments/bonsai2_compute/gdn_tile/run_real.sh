#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ $# != 3 ]]; then
  echo "usage: $0 LLAMA_SOURCE LLAMA_INSTALL MODEL.gguf" >&2; exit 2
fi
llama_source="$(cd "$1" && pwd)"
llama_install="$(cd "$2" && pwd)"
model="$3"
rows="${GDN_VECTOR_ROWS:-8}"
[[ "$rows" == 8 || "$rows" == 16 ]] || { echo "GDN_VECTOR_ROWS must be8 or16" >&2; exit 2; }
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"; mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-gdn-tile-real.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math -DGDN_VECTOR_ROWS="$rows" \
  -I"$repo/host/llama" -I"$repo/host/engine/experimental" \
  -I"$llama_source/include" -I"$llama_source/ggml/include" \
  "$here/real_vectors.cpp" "$repo/host/engine/experimental/bonsai2_precision.cpp" \
  -L"$llama_install/lib" -Wl,-rpath,"$llama_install/lib" \
  -lllama -lggml -lggml-base -lggml-cpu -o "$work/real_vectors"
"$work/real_vectors" "$model" "$work" 2>"$work/reference.log" | tee "$work/numeric.jsonl"
for shape in 4:1 8:1 4:2 8:2; do
  lanes="${shape%:*}"; contexts="${shape#*:}"; name="${lanes}x${contexts}"
  if (( lanes * contexts > rows )); then continue; fi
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
  "$work/obj$name/Vbonsai2_gdn_tile" "$work/vectors.hex" --vectors-only | tee "$work/results$name.log"
done
