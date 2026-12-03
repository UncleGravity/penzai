#!/usr/bin/env bash
set -euo pipefail

verify_dir="$(cd "$(dirname "$0")"; while [[ ! -f production_sources.sh ]]; do cd ..; done; pwd)"
repo="$(cd "$verify_dir/../.." && pwd)"
cd "$repo"
rm -rf build/fpga-verify/penzai-logits-obj
verilator --binary --timing -Wall -Wno-fatal \
  --top-module tb \
  --Mdir build/fpga-verify/penzai-logits-obj \
  fpga/rtl/projection/logits_sink.v \
  fpga/verify/sim/unit/projection/logits/tb.sv
build/fpga-verify/penzai-logits-obj/Vtb
