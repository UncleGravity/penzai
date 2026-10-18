#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
[[ $# == 3 || $# == 4 ]] || { echo "usage: $0 MODEL.gguf PRISM_SOURCE PRISM_INSTALL [CAPTURES]" >&2; exit 2; }
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-wide}"
captures="${4:-$repo/.zig-cache/bonsai2-bounded}"
mkdir -p "$work/clean" "$work/stalled"
BONSAI2_TEST_SOURCE="$here/tb.cpp" WORK_DIR="$work/build" \
  CXX="${CXX:-/usr/bin/clang++}" FWHT_TILE=1 SCRATCH_FAST=0 EXTENDED_Q8=1 BONSAI2_STALLS=0 \
  BONSAI2_OUTPUT_DIR="$work/clean/outputs" bash "$here/../run.sh" "$1" "$2" "$3" "$captures" \
  | tee "$work/clean/results.log"
BONSAI2_STALLS=1 BONSAI2_OUTPUT_DIR="$work/stalled/outputs" \
  "$work/build/obj/Vbonsai2_compute_sim" "$1" "$captures" | tee "$work/stalled/results.log"
python3 - "$work" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]);a=p/'clean/outputs';b=p/'stalled/outputs'
names=sorted(x.name for x in a.iterdir())
assert len(names)==8 and names==sorted(x.name for x in b.iterdir())
for n in names: assert (a/n).read_bytes()==(b/n).read_bytes(),n
print('PASS wide clean/stalled files identical:',len(names))
PY
