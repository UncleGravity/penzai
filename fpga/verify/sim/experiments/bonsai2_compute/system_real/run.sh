#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
[[ $# == 3 || $# == 5 ]] || { echo "usage: $0 MODEL PRISM_SOURCE PRISM_INSTALL [FULL_GROUP_OUTPUTS WIDE_OUTPUTS]" >&2; exit 2; }
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-system-real}"
prism_source="$(cd "$2" && pwd)"
prism_install="$(cd "$3" && pwd)"
full="${4:-$repo/.zig-cache/bonsai2-full-group/clean/outputs}"
wide="${5:-$repo/.zig-cache/bonsai2-wide-final/clean/outputs}"
mkdir -p "$work/clean" "$work/stalled"
BONSAI2_SYSTEM_TEST_SOURCE="$here/tb.cpp" \
BONSAI2_SYSTEM_CFLAGS="-ffp-contract=off -fno-fast-math -I$repo/host/llama -I$prism_source/include -I$prism_source/ggml/include" \
BONSAI2_SYSTEM_LDFLAGS="-L$prism_install/lib -Wl,-rpath,$prism_install/lib -lggml -lggml-base -lggml-cpu -lllama" \
BONSAI2_STALLS=0 BONSAI2_OUTPUT_DIR="$work/clean/outputs" WORK_DIR="$work/build" \
  bash "$here/../system/run.sh" "$1" "$full" "$wide" | tee "$work/clean/results.log"
BONSAI2_STALLS=1 BONSAI2_OUTPUT_DIR="$work/stalled/outputs" \
  "$work/build/obj/Vbonsai2_system" "$1" "$full" "$wide" | tee "$work/stalled/results.log"
python3 - "$work" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]);a=p/'clean/outputs';b=p/'stalled/outputs'
names=sorted(x.name for x in a.iterdir())
assert len(names)==8 and names==sorted(x.name for x in b.iterdir())
for n in names:assert (a/n).read_bytes()==(b/n).read_bytes(),n
print('PASS system DDR clean/stalled files identical:',len(names))
PY
