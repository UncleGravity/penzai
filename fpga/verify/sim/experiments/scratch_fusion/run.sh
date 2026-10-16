#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-scratch-fusion.XXXXXX")"
trap 'rm -rf "$work"' EXIT

if [[ $# -gt 1 ]]; then
  echo "usage: $0 [generated-recipes.hex]" >&2
  exit 2
fi
if [[ $# -eq 1 ]]; then
  recipe_file="$1"
else
  recipe_file="$work/recipes.hex"
  "${ZIG:-zig}" run --dep scratch_experiment \
    -Mroot="$here/recipes.zig" \
    -Mscratch_experiment="$repo/host/engine/scratch_experiment.zig" \
    > "$recipe_file"
fi
[[ "$(wc -l < "$recipe_file")" -eq 24 ]]

verilator --binary --timing --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
  -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
  -I"$repo/fpga/rtl/engine" -I"$repo/fpga/rtl/vector" \
  --Mdir "$work/obj" --top-module scratch_fusion_tb \
  "$here/tb.sv" \
  "$repo/fpga/experiments/scratch_fusion/engine.v" \
  "$repo/fpga/rtl/engine/arenas.v" \
  "$repo/fpga/rtl/vector/vector_service.v" \
  "$repo/fpga/rtl/vector/shared_q8.v" \
  "$repo/fpga/rtl/vector/rms_reduce4.v" \
  "$repo/fpga/rtl/vector/norm_apply4.v" \
  "$repo/fpga/rtl/vector/q8_pack4.v" \
  "$repo/fpga/rtl/vector/q8_block.v" \
  "$repo/fpga/rtl/vector/rms_inverse.v" \
  "$repo/fpga/rtl/lib/fmul.v" \
  "$repo/fpga/rtl/lib/fadd.v"
results_dir="$repo/.zig-cache/fpga-verify/scratch-fusion"
mkdir -p "$results_dir"
"$work/obj/Vscratch_fusion_tb" +recipes="$recipe_file" | tee "$results_dir/results.log"
