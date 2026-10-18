#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-gdn-service}"
mkdir -p "$work"
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
  -I"$repo/host/engine/experimental" "$here/../gdn_tile/vectors.cpp" -o "$work/vectors"
"$work/vectors" "$work/vectors.hex" > "$work/numeric.json"
"${VERILATOR:-verilator}" --cc --exe --build -j 4 -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL --Mdir "$work/obj" --top-module bonsai2_gdn_service \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -I$repo/host/engine/experimental" \
  "$here/tb.cpp" "$repo/host/engine/experimental/bonsai2_packed.cpp" \
  "$repo/fpga/experiments/bonsai2_compute/gdn_service.v" \
  "$repo/fpga/experiments/bonsai2_compute/gdn_tile.v" \
  "$repo/fpga/experiments/bonsai2_compute/state_f16.v" \
  "$repo/fpga/rtl/vector/f32_to_f16.v" \
  "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_gdn_service" "$work/vectors.hex" | tee "$work/results.log"
if [[ $# == 1 ]]; then
  "$work/obj/Vbonsai2_gdn_service" "$1" --real | tee "$work/real-results.log"
elif [[ $# != 0 ]]; then
  echo "usage: $0 [REAL_TILE_VECTORS.hex]" >&2; exit 2
fi
