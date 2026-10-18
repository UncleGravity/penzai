#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"
  mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-pack.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
python3 "$here/vectors.py" "$work" | tee "$work/vectors.json"
"${VERILATOR:-verilator}" --binary --timing --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
  -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY -Wno-BLKSEQ \
  --Mdir "$work/obj" --top-module bonsai2_pack_tb \
  "$here/tb.sv" "$repo/fpga/experiments/bonsai2_compute/pack.v" \
  "$repo/fpga/rtl/vector/q8_block.v" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_pack_tb" +inputs="$work/inputs.hex" +records="$work/records.hex" | tee "$work/results.log"
