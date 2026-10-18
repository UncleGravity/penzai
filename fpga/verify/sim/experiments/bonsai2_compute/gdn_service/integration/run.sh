#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-gdn-service/integration}"
if [[ $# != 2 ]]; then echo "usage: $0 SYNTHETIC_VECTORS.hex REAL_VECTORS.hex" >&2; exit 2; fi
mkdir -p "$work"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY -Wno-UNUSEDSIGNAL \
  --top-module bonsai2_gdn_service_sim --Mdir "$work/obj" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -I$repo/host/engine/experimental" \
  "$here/sim.sv" "$here/tb.cpp" "$repo/host/engine/experimental/bonsai2_packed.cpp" \
  "$repo/fpga/experiments/bonsai2_compute/gdn_service.v" \
  "$repo/fpga/experiments/bonsai2_compute/gdn_tile.v" \
  "$repo/fpga/experiments/bonsai2_compute/state_f16.v" \
  "$repo/fpga/rtl/vector/f32_to_f16.v" "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" \
  "$repo/fpga/experiments/bonsai2_bounded/scratch.v" "$repo/fpga/rtl/engine/arenas.v" \
  "$repo/fpga/verify/qor/vivado_ooc/bonsai2_compute/scratch_memory.sv" \
  > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_gdn_service_sim.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_gdn_service_sim" "$1" "$2" | tee "$work/results.log"
