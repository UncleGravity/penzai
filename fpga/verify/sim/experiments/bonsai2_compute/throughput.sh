#!/usr/bin/env bash
# Compile each hardware choice once; run identical model inputs with and without
# artificial backpressure. No bitstream or board access is involved.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 MODEL.gguf PRISM_SOURCE PRISM_INSTALL [CANONICAL_CAPTURE_DIR]" >&2
  exit 2
fi
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-throughput}"
captures="${4:-$repo/.zig-cache/bonsai2-bounded}"
mkdir -p "$work"
for variant in baseline fast tile combined; do
  tile=0; fast=0
  case "$variant" in fast) fast=1;; tile) tile=1;; combined) tile=1; fast=1;; esac
  clean="$work/$variant-clean"
  stalled="$work/$variant-stalled"
  mkdir -p "$clean" "$stalled"
  echo "Measuring $variant (no injected stalls)"
  FWHT_TILE="$tile" SCRATCH_FAST="$fast" BONSAI2_STALLS=0 \
    BONSAI2_OUTPUT_DIR="$clean/outputs" WORK_DIR="$clean" \
    bash "$here/run.sh" "$1" "$2" "$3" "$captures" > "$clean/run.log" 2>&1 || {
      cat "$clean/run.log" >&2; exit 1;
    }
  echo "Checking $variant (injected request/response/weight stalls)"
  BONSAI2_STALLS=1 BONSAI2_OUTPUT_DIR="$stalled/outputs" \
    "$clean/obj/Vbonsai2_compute_sim" "$1" "$captures" > "$stalled/results.log"
done
python3 "$here/throughput.py" "$work"
