#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"
  mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-fwht-tile.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
python3 "$here/../fwht/vectors.py" "$work/vectors.hex" | tee "$work/numeric.json"
# Identical descriptor, memory-stall model and vectors for both architectures.
for tile in 0 1; do
  "${VERILATOR:-verilator}" --binary --timing --assert -Wall -Wno-fatal \
    -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
    -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY -Wno-BLKSEQ \
    -GTILE="$tile" --Mdir "$work/obj-$tile" --top-module bonsai2_fwht_tile_tb \
    "$here/tb.sv" "$repo/fpga/experiments/bonsai2_compute/fwht512.v" \
    "$repo/fpga/experiments/bonsai2_compute/fwht512_tile.v" \
    "$repo/fpga/rtl/lib/fadd.v" "$repo/fpga/rtl/lib/fmul.v" \
    > "$work/build-$tile.log" 2>&1 || { cat "$work/build-$tile.log" >&2; exit 1; }
  "$work/obj-$tile/Vbonsai2_fwht_tile_tb" +vectors="$work/vectors.hex" | tee "$work/results-$tile.log"
done
