#!/usr/bin/env bash
# Keep the original selected-row benchmark as run.sh's default. This target
# substitutes only its C++ driver and builds the routed tile/registered RTL.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 MODEL.gguf PRISM_SOURCE PRISM_INSTALL [CAPTURES]" >&2
  exit 2
fi
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-full-group}"
captures="${4:-$repo/.zig-cache/bonsai2-bounded}"
mkdir -p "$work/clean" "$work/stalled"
BONSAI2_TEST_SOURCE="$here/tb.cpp" WORK_DIR="$work/build" \
  CXX="${CXX:-/usr/bin/clang++}" FWHT_TILE=1 SCRATCH_FAST=0 BONSAI2_STALLS=0 \
  BONSAI2_OUTPUT_DIR="$work/clean/outputs" bash "$here/../run.sh" "$1" "$2" "$3" "$captures" \
  | tee "$work/clean/results.log"
BONSAI2_STALLS=1 BONSAI2_OUTPUT_DIR="$work/stalled/outputs" \
  "$work/build/obj/Vbonsai2_compute_sim" "$1" "$captures" | tee "$work/stalled/results.log"
python3 "$here/verify.py" "$work" "$1" "$captures" "$3"
