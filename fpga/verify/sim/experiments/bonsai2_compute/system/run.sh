#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-system}"
test_source="${BONSAI2_SYSTEM_TEST_SOURCE:-$here/tb.cpp}"
mkdir -p "$work"
sources=()
while IFS= read -r source; do sources+=("$repo/$source"); done < "$here/sources.f"
link_flags=()
if [[ -n "${BONSAI2_SYSTEM_LDFLAGS:-}" ]]; then link_flags=(-LDFLAGS "$BONSAI2_SYSTEM_LDFLAGS"); fi
observe_flags=()
if [[ "${BONSAI2_SYSTEM_OBSERVE_INTERNALS:-0}" == 1 ]]; then observe_flags=(--public-flat-rw); fi
# Preserve the exact tested closure before other independently owned services
# evolve. This evidence belongs to the experiment, not the production build.
python3 - "$repo" "$work" "$here" "$test_source" <<'PY'
from pathlib import Path
import hashlib,json,sys
root,work,here,test_source=map(Path,sys.argv[1:]); paths=(here/'sources.f').read_text().splitlines()
paths += [str((here/name).relative_to(root)) for name in ['fixture.h','run.sh','sources.f']]
paths += [str(test_source.resolve().relative_to(root))]
paths += ['fpga/verify/sim/experiments/bonsai2_compute/dma/axi_fixture.h', 'fpga/experiments/bonsai2_compute/nonlinear_coeffs.vh', 'fpga/rtl/lib/fmt.vh', 'fpga/rtl/attention/flash_luts.vh']
manifest={}
for name in paths:
    source=root/name; data=source.read_bytes(); destination=work/'frozen_sources'/name
    destination.parent.mkdir(parents=True,exist_ok=True); destination.write_bytes(data)
    manifest[name]=hashlib.sha256(data).hexdigest()
(work/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
PY
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
 -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PROCASSINIT \
 -I"$repo/fpga/rtl/lib" -I"$repo/fpga/rtl/vector" -I"$repo/fpga/rtl/attention" -I"$repo/fpga/experiments/bonsai2_compute" \
 --top-module bonsai2_system -GLOCAL_STREAM="${BONSAI2_LOCAL_STREAM:-0}" -GADDR_W="${BONSAI2_SYSTEM_ADDR_W:-40}" --Mdir "$work/obj" -CFLAGS "-std=c++17 -O2 ${BONSAI2_SYSTEM_CFLAGS:-}" \
 "${observe_flags[@]}" \
 "${link_flags[@]}" \
 "${sources[@]}" "$test_source" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
# Verilator can auto-load modules from include directories. Require every
# actual RTL dependency to be listed in the frozen closure, not merely present
# in the checkout, so the same snapshot can elaborate remotely in Vivado.
python3 - "$repo" "$work" <<'PY_CHECK'
from pathlib import Path
import json,re,sys
root,work=map(Path,sys.argv[1:]);root=root.resolve();manifest=json.loads((work/'source-manifest.json').read_text());actual=[]
for line in (work/'obj/Vbonsai2_system__verFiles.dat').read_text().splitlines():
    if not line.startswith('S'):continue
    source=Path(re.findall(r'"([^"]+)"',line)[-1]).resolve()
    if source.suffix not in {'.v','.sv','.vh'}:continue
    try:name=str(source.relative_to(root))
    except ValueError:
        assert source.name=='verilated_std.sv' and '/share/verilator/include/' in str(source),'External RTL dependency: '+str(source)
        actual.append(str(source));continue
    assert name in manifest,'Untracked RTL dependency: '+name;actual.append(name)
(work/'actual-rtl-dependencies.json').write_text(json.dumps(sorted(actual),indent=2)+'\n')
PY_CHECK
make -C "$work/obj" -f Vbonsai2_system.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
python3 - "$repo" "$work" <<'PY'
from pathlib import Path
import hashlib,json,sys
root,work=map(Path,sys.argv[1:])
for name,expected in json.loads((work/'source-manifest.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, 'Source changed during compilation: '+name
PY
# Compilation has now consumed and validated the frozen source closure. Later
# edits cannot change this binary, so long model replays do not freeze the tree.
if [[ "${BONSAI2_SYSTEM_BUILD_ONLY:-0}" == 1 ]]; then exit 0; fi
"$work/obj/Vbonsai2_system" "$@" | tee "$work/results.log"
