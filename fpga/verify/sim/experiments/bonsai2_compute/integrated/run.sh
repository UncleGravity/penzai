#!/usr/bin/env bash
# Validate the exact registered timing composition against the earlier,
# independently CPU-checked arithmetic benchmark. This is not a speed test:
# the sampled drive/observe shell deliberately adds external transport cycles.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ $# -lt 3 || $# -gt 5 ]]; then
  echo "usage: $0 MODEL.gguf PRISM_SOURCE PRISM_INSTALL [CAPTURES] [GOLDEN_OUTPUTS]" >&2
  exit 2
fi
captures="${4:-$repo/.zig-cache/bonsai2-bounded}"
golden="${5:-$repo/.zig-cache/bonsai2-throughput/baseline-clean/outputs}"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-integrated-sim}"
qor="$repo/fpga/verify/qor/vivado_ooc/bonsai2_compute"
mkdir -p "$work"
python3 - "$golden" "$work" <<'PY'
import hashlib,json,sys
from pathlib import Path
golden,work=map(Path,sys.argv[1:])
paths=sorted(golden.iterdir())
assert len(paths)==36 and all(p.is_file() for p in paths), 'expected36 measured output files'
assert sum(p.stat().st_size for p in paths)==637568, 'wrong measured output size'
(work/'golden_sources.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2)+'\n')
PY
sources=()
while IFS= read -r source; do
  case "$source" in ''|'#'*|*.vh) continue;; esac
  sources+=("$repo/$source")
done < "$qor/sources.f"
for variant in ${VARIANTS:-baseline combined}; do
  extra=(); tile=0
  case "$variant" in
    baseline) ;;
    fast) extra+=(-DBONSAI2_FAST_SCRATCH);;
    tile) tile=1;;
    combined) tile=1; extra+=(-DBONSAI2_FAST_SCRATCH);;
    *) echo "unknown variant: $variant" >&2; exit 2;;
  esac
  out="$work/$variant"; mkdir -p "$out"
  "${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
    -Wno-DECLFILENAME -Wno-PROCASSINIT -Wno-UNUSEDSIGNAL \
    -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
    -I"$repo/fpga/rtl/lib" -I"$repo/fpga/rtl/vector" \
    --Mdir "$out/obj" --top-module bonsai2_compute_integrated -GFWHT_TILE="$tile" \
    -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -I$repo/host/llama -I$2/include -I$2/ggml/include" \
    -LDFLAGS "-L$3/lib -Wl,-rpath,$3/lib -lggml -lggml-base -lggml-cpu -lllama" \
    "$qor/integrated.sv" "$qor/scratch_memory.sv" "$here/tb.cpp" \
    "$repo/host/engine/experimental/bonsai2_device.cpp" "${sources[@]}" \
    "$repo/fpga/experiments/bonsai2_compute/fwht512_tile.v" \
    "$repo/fpga/experiments/bonsai2_bounded/scratch_fast.v" "${extra[@]}" \
    > "$out/verilate.log" 2>&1 || { cat "$out/verilate.log" >&2; exit 1; }
  make -C "$out/obj" -f Vbonsai2_compute_integrated.mk -j4 \
    CXX="${CXX:-clang++}" LINK="${CXX:-clang++}" > "$out/build.log" 2>&1 || {
      cat "$out/build.log" >&2; exit 1;
    }
  "$out/obj/Vbonsai2_compute_integrated" "$1" "$captures" "$golden" | tee "$out/results.log"
done
