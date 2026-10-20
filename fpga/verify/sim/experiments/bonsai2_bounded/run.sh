#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
# A supplied WORK_DIR retains the binary for additional +trace=... replays.
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"
  mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-scratch.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
if [[ $# -gt 1 ]]; then echo "usage: $0 [trace.txt]" >&2; exit 2; fi
case "${EXTENDED_Q8:-0}" in 0|1) ;; *) echo "EXTENDED_Q8 must be0 or1" >&2; exit 2;; esac
args=()
if [[ $# -eq 1 ]]; then args+=(+trace="$1"); fi
"${VERILATOR:-verilator}" --binary --timing --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
  -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY -Wno-BLKSEQ \
  --Mdir "$work/obj" --top-module bonsai2_scratch_tb -GEXTENDED_Q8="${EXTENDED_Q8:-0}" -GSTAGED_ADMISSION="${STAGED_ADMISSION:-1}" \
  "$here/tb.sv" "$repo/fpga/experiments/bonsai2_bounded/scratch.v" \
  "$repo/fpga/rtl/engine/arenas.v" > "$work/build.log" 2>&1 || {
    cat "$work/build.log" >&2; exit 1;
  }
"$work/obj/Vbonsai2_scratch_tb" "${args[@]}"
