#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-scratch-projection.XXXXXX")"
trap 'rm -rf "$work"' EXIT

if [[ $# -gt 1 ]]; then
  echo "usage: $0 [generated-recipes.hex]" >&2
  exit 2
fi
if [[ $# -eq 1 ]]; then
  recipe_file="$1"
else
  recipe_file="$work/recipes.hex"
  "${ZIG:-zig}" run --dep runner \
    -Mroot="$here/recipes.zig" \
    --dep shared -Mrunner="$repo/host/engine/runner.zig" \
    -Mshared="$repo/shared/root.zig" \
    > "$recipe_file"
fi
scratch_mode="${PENZAI_SCRATCH_MODE:-projection}"
simulation_args=(+recipes="$recipe_file")
case "$scratch_mode" in
  projection) expected_words=112 ;;
  ffn) expected_words=80; simulation_args+=(+ffn) ;;
  *) echo "unknown scratch experiment mode: $scratch_mode" >&2; exit 2 ;;
esac
[[ "$(wc -l < "$recipe_file")" -eq "$expected_words" ]]

verilator --binary --timing --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
  -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
  -I"$repo/fpga/rtl/engine" -I"$repo/fpga/rtl/vector" -I"$repo/fpga/rtl/lib" \
  --Mdir "$work/obj" --top-module scratch_projection_tb \
  "$here/tb.sv" \
  "$repo/fpga/experiments/scratch_projection/engine.v" \
  "$repo/fpga/experiments/scratch_fusion/engine.v" \
  "$repo/fpga/rtl/engine/arenas.v" \
  "$repo/fpga/rtl/vector/vector_service.v" \
  "$repo/fpga/rtl/vector/shared_q8.v" \
  "$repo/fpga/rtl/vector/rms_reduce4.v" \
  "$repo/fpga/rtl/vector/norm_apply4.v" \
  "$repo/fpga/rtl/vector/q8_pack4.v" \
  "$repo/fpga/rtl/vector/q8_block.v" \
  "$repo/fpga/rtl/vector/rms_inverse.v" \
  "$repo/fpga/rtl/vector/residual4.v" \
  "$repo/fpga/rtl/vector/rope4.v" \
  "$repo/fpga/rtl/vector/f32_to_f16.v" \
  "$repo/fpga/rtl/vector/swiglu.v" \
  "$repo/fpga/rtl/projection/projection_service.v" \
  "$repo/fpga/rtl/projection/sink.v" \
  "$repo/fpga/rtl/projection/engine.v" \
  "$repo/fpga/rtl/projection/dot4.v" \
  "$repo/fpga/rtl/projection/ternary_select.v" \
  "$repo/fpga/rtl/projection/digit_accum.v" \
  "$repo/fpga/rtl/projection/gemm.v" \
  "$repo/fpga/rtl/projection/emit_stream.v" \
  "$repo/fpga/rtl/projection/logits_sink.v" \
  "$repo/fpga/rtl/lib/fma.v" \
  "$repo/fpga/rtl/lib/fmul.v" \
  "$repo/fpga/rtl/lib/fadd.v"
results_dir="$repo/.zig-cache/fpga-verify/scratch-$scratch_mode"
mkdir -p "$results_dir"
"$work/obj/Vscratch_projection_tb" "${simulation_args[@]}" | tee "$results_dir/results.log"
