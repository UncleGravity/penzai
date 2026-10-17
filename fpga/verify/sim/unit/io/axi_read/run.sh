#!/usr/bin/env bash
set -euo pipefail

verify_dir="$(cd "$(dirname "$0")"; while [[ ! -f production_sources.sh ]]; do cd ..; done; pwd)"
repo="$(cd "$verify_dir/../.." && pwd)"
OBJ="$(mktemp -d "${TMPDIR:-/tmp}/penzai-engine-axi-read.XXXXXX")"
trap 'rm -rf "$OBJ"' EXIT

for top in tb quad_tb; do
  verilator --binary --timing --assert -Wall -Wno-fatal \
    --Mdir "$OBJ/$top" --top-module "$top" \
    "$repo/fpga/rtl/io/axi_read128.v" \
    "$repo/fpga/rtl/io/weight_quad128.v" \
    "$repo/fpga/verify/sim/unit/io/axi_read/$top.sv"
  "$OBJ/$top/V$top"
done
