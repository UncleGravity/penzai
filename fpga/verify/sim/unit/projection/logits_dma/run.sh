#!/usr/bin/env bash
set -euo pipefail

verify_dir="$(cd "$(dirname "$0")"; while [[ ! -f production_sources.sh ]]; do cd ..; done; pwd)"
repo="$(cd "$verify_dir/../.." && pwd)"
OBJ="$repo/build/fpga-verify/penzai-logits-dma-obj"
rm -rf "$OBJ"
mkdir -p "$OBJ"

verilator --binary --timing -Wall -Wno-fatal \
  --top-module tb --Mdir "$OBJ" \
  "$repo/fpga/verify/sim/unit/projection/logits_dma/tb.sv" \
  "$repo/fpga/rtl/projection/logits_dma_packer.v" \
  "$repo/fpga/rtl/io/axi_write128.v" \
  -o sim
"$OBJ/sim"
