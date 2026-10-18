#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 MODEL.gguf PRISM_SOURCE PRISM_INSTALL [CANONICAL_CAPTURE_DIR]" >&2
  exit 2
fi
model="$1"
prism_source="$2"
prism_install="$3"
captures="${4:-$repo/.zig-cache/bonsai2-bounded}"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-compute}"
tile="${FWHT_TILE:-0}"
fast="${SCRATCH_FAST:-0}"
extended="${EXTENDED_Q8:-0}"
norm_extended="${EXTENDED_NORM:-0}"
[[ "$tile" =~ ^[01]$ && "$fast" =~ ^[01]$ && "$extended" =~ ^[01]$ && "$norm_extended" =~ ^[01]$ ]] || { echo "FWHT_TILE, SCRATCH_FAST, EXTENDED_Q8 and EXTENDED_NORM must be0 or1" >&2; exit 2; }
[[ "$extended" != 1 || "$fast" == 0 ]] || { echo "extended Q8 requires registered scratch" >&2; exit 2; }
extra=()
if [[ "$tile" == 1 ]]; then
  extra+=("$repo/fpga/experiments/bonsai2_compute/fwht512_tile.v")
fi
if [[ "$fast" == 1 ]]; then
  extra+=(-DBONSAI2_FAST_SCRATCH "$repo/fpga/experiments/bonsai2_bounded/scratch_fast.v")
fi
mkdir -p "$work"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
  -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
  -I"$repo/fpga/rtl/lib" -I"$repo/fpga/rtl/vector" \
  --Mdir "$work/obj" --top-module bonsai2_compute_sim -GFWHT_TILE="$tile" -GEXTENDED_Q8="$extended" -GEXTENDED_NORM="$norm_extended" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -I$repo/host/llama -I$prism_source/include -I$prism_source/ggml/include" \
  -LDFLAGS "-L$prism_install/lib -Wl,-rpath,$prism_install/lib -lggml -lggml-base -lggml-cpu -lllama" \
  "$here/sim.sv" "${BONSAI2_TEST_SOURCE:-$here/tb.cpp}" \
  "$repo/host/engine/experimental/bonsai2_device.cpp" \
  "$repo/fpga/experiments/bonsai2_compute/engine.sv" \
  "$repo/fpga/experiments/bonsai2_compute/norm.v" \
  "$repo/fpga/experiments/bonsai2_compute/fwht512.v" \
  "$repo/fpga/experiments/bonsai2_compute/pack.v" \
  "$repo/fpga/experiments/bonsai2_compute/projection.v" \
  "$repo/fpga/experiments/bonsai2_bounded/scratch.v" \
  "$repo/fpga/rtl/engine/arenas.v" \
  "$repo/fpga/rtl/vector/rms_reduce4.v" "$repo/fpga/rtl/vector/rms_inverse.v" \
  "$repo/fpga/rtl/vector/q8_block.v" \
  "$repo/fpga/rtl/projection/engine.v" "$repo/fpga/rtl/projection/dot4.v" \
  "$repo/fpga/rtl/projection/digit_accum.v" "$repo/fpga/rtl/projection/ternary_select.v" \
  "$repo/fpga/rtl/projection/gemm.v" "$repo/fpga/rtl/projection/emit_stream.v" \
  "$repo/fpga/rtl/lib/fma.v" "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" \
  "${extra[@]}" \
  > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_compute_sim.mk -j4 \
  CXX="${CXX:-clang++}" LINK="${CXX:-clang++}" > "$work/build.log" 2>&1 || {
    cat "$work/build.log" >&2; exit 1;
  }
BONSAI2_OUTPUT_DIR="${BONSAI2_OUTPUT_DIR:-$work/outputs}" \
  "$work/obj/Vbonsai2_compute_sim" "$model" "$captures" | tee "$work/results.log"
