#!/usr/bin/env bash
set -euo pipefail

verify_dir="$(cd "$(dirname "$0")"; while [[ ! -f production_sources.sh ]]; do cd ..; done; pwd)"
repo="$(cd "$verify_dir/../.." && pwd)"
out="$repo/build/fpga-verify/penzai-attention-service"
rm -rf "$out"
mkdir -p "$out"

verilator --binary --timing --assert -Wall -Wno-fatal \
  --top-module tb --Mdir "$out/obj" -o "$out/sim" \
  -I"$repo/fpga/rtl" \
  -I"$repo/fpga/rtl/lib" \
  -I"$repo/fpga/rtl/attention" \
  "$repo/fpga/verify/sim/unit/attention/service/tb.sv" \
  "$repo/fpga/rtl/attention/attention_service.v" \
  "$repo/fpga/rtl/attention/flash_query_gather.v" \
  "$repo/fpga/rtl/attention/kv_join8.v" \
  "$repo/fpga/rtl/attention/flash_groups8.v" \
  "$repo/fpga/rtl/attention/flash_output_q8.v" \
  "$repo/fpga/rtl/vector/q8_pack4.v" \
  "$repo/fpga/rtl/vector/q8_block.v" \
  "$repo/fpga/rtl/attention/flash_kernel.v" \
  "$repo/fpga/rtl/attention/fp_dot.v" \
  "$repo/fpga/rtl/attention/fp_axpy8.v" \
  "$repo/fpga/rtl/attention/flash_softmax.v" \
  "$repo/fpga/rtl/lib/exp.v" \
  "$repo/fpga/rtl/lib/interp.v" \
  "$repo/fpga/rtl/lib/fadd.v" \
  "$repo/fpga/rtl/lib/fmul.v" \
  "$repo/fpga/rtl/lib/cvt.v" \
  "$repo/fpga/rtl/lib/reduce.v" \
  "$repo/fpga/rtl/lib/recip.v"

"$out/sim"

verilator --binary --timing --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-PROCASSINIT \
  --top-module history_readers_tb --Mdir "$out/history-obj" -o "$out/history-sim" \
  "$repo/fpga/verify/sim/unit/attention/service/history_readers_tb.sv" \
  "$repo/fpga/rtl/attention/kv_join8.v" \
  "$repo/fpga/rtl/io/axi_read128.v"

"$out/history-sim"
