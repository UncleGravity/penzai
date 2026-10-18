#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
if [[ $# -ne 0 ]]; then echo "usage: $0" >&2; exit 2; fi
if [[ -n "${WORK_DIR:-}" ]]; then
  work="$WORK_DIR"
  mkdir -p "$work"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-bonsai2-scratch-fast.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
fi
# Reuse every mapping, canary, tag, malformed-request, backpressure and shared
# reset/clear case from the maintained baseline bench without editing it. Only
# the selected module name and an extra timing task/call differ in generated TBs.
python3 - "$repo" "$here" "$work" <<'PY'
from pathlib import Path
import sys
repo,here,work=map(Path,sys.argv[1:])
base=(repo/'fpga/verify/sim/experiments/bonsai2_bounded/tb.sv').read_text()
tasks=(here/'throughput.vh').read_text()
assert base.count('    integer fd,fields;') == 1
assert base.count('        rst_n=1;') == 1
base=base.replace('    integer fd,fields;',tasks+'\n    integer fd,fields;')
base=base.replace('        rst_n=1;','        rst_n=1;\n        throughput_tests();\n        additional_commit_cancellation_tests();')
for variant in ['baseline','fast']:
    text=base
    if variant=='fast':
        assert text.count('bonsai2_scratch_adapter dut') == 1
        text=text.replace('bonsai2_scratch_adapter dut','bonsai2_scratch_adapter_fast dut')
    (work/(variant+'.sv')).write_text(text)
PY
for variant in baseline fast; do
  source="$repo/fpga/experiments/bonsai2_bounded/scratch.v"
  if [[ "$variant" == fast ]]; then source="$repo/fpga/experiments/bonsai2_bounded/scratch_fast.v"; fi
  "${VERILATOR:-verilator}" --binary --timing --assert -Wall -Wno-fatal \
    -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
    -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY -Wno-BLKSEQ \
    --Mdir "$work/$variant-obj" --top-module bonsai2_scratch_tb \
    "$work/$variant.sv" "$source" "$repo/fpga/rtl/engine/arenas.v" \
    > "$work/$variant-build.log" 2>&1 || { cat "$work/$variant-build.log" >&2; exit 1; }
  "$work/$variant-obj/Vbonsai2_scratch_tb" | tee "$work/$variant.log"
done
python3 "$here/compare.py" "$work/baseline.log" "$work/fast.log" "$work/comparison.json"
