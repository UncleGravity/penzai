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
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"; mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-gdn-tile-real.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
  -I"$repo/host/llama" -I"$repo/host/engine/experimental" \
  -I"$llama_source/include" -I"$llama_source/ggml/include" \
  "$here/real_vectors.cpp" "$repo/host/engine/experimental/bonsai2_precision.cpp" \
  -L"$llama_install/lib" -Wl,-rpath,"$llama_install/lib" \
  -lllama -lggml -lggml-base -lggml-cpu -o "$work/real_vectors"
"$work/real_vectors" "$model" "$work" 2>"$work/reference.log" | tee "$work/numeric.jsonl"
for lanes in 4 8; do
  "${VERILATOR:-verilator}" --cc --exe --build -j 4 -Wall -Wno-fatal \
    -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL \
    --Mdir "$work/obj$lanes" --top-module bonsai2_gdn_tile -GLANES="$lanes" \
    -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -DTEST_LANES=$lanes" \
    "$here/tb.cpp" "$repo/fpga/experiments/bonsai2_compute/gdn_tile.v" \
    "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" \
    > "$work/build$lanes.log" 2>&1 || { cat "$work/build$lanes.log" >&2; exit 1; }
  "$work/obj$lanes/Vbonsai2_gdn_tile" "$work/vectors.hex" --vectors-only | tee "$work/results$lanes.log"
done
