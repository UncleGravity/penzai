#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"
  mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-fwht.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
python3 "$here/vectors.py" "$work/vectors.hex" | tee "$work/numeric.json"
"${VERILATOR:-verilator}" --binary --timing --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
  -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY -Wno-BLKSEQ \
  --Mdir "$work/obj" --top-module bonsai2_fwht_tb \
  "$here/tb.sv" "$repo/fpga/experiments/bonsai2_compute/fwht512.v" \
  "$repo/fpga/rtl/lib/fadd.v" "$repo/fpga/rtl/lib/fmul.v" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_fwht_tb" +vectors="$work/vectors.hex" | tee "$work/results.log"
