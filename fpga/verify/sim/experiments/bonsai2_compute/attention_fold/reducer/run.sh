#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-attention-fold/reducer}"
mkdir -p "$work/frozen"
python3 - "$repo" "$here" "$work" <<'PY'
from pathlib import Path
import hashlib,json,sys
root,here,work=map(Path,sys.argv[1:]);names=['fpga/rtl/lib/fadd.v','fpga/rtl/lib/reduce.v','fpga/rtl/lib/reduce32_folded.v']
names += [str(p.relative_to(root)) for p in (here/'sim.sv',here/'tb.cpp',here/'run.sh')]
manifest={}
for name in names:
 data=(root/name).read_bytes();p=work/'frozen'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);manifest[name]=hashlib.sha256(data).hexdigest()
(work/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
PY
frozen="$work/frozen"
test="$frozen/${here#"$repo/"}"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-UNUSEDSIGNAL --top-module sim --Mdir "$work/obj" \
 -CFLAGS '-std=c++17 -O2' "$test/sim.sv" "$frozen/fpga/rtl/lib/reduce32_folded.v" \
 "$frozen/fpga/rtl/lib/fadd.v" "$frozen/fpga/rtl/lib/reduce.v" "$test/tb.cpp" >"$work/verilate.log" 2>&1
make -C "$work/obj" -f Vsim.mk -j2 CXX="${CXX:-clang++}" LINK="${CXX:-clang++}" >"$work/build.log" 2>&1
"$work/obj/Vsim" | tee "$work/results.log"
python3 - "$work" <<'PY'
from pathlib import Path
import hashlib,json,sys
w=Path(sys.argv[1]);r=json.loads((w/'results.log').read_text());assert r['status']=='pass'
names=['source-manifest.json','results.log','verilate.log','build.log','obj/Vsim']
m={'passed':True,'result':r,'sources':json.loads((w/'source-manifest.json').read_text()),'artifacts_sha256':{n:hashlib.sha256((w/n).read_bytes()).hexdigest() for n in names}}
(w/'final-manifest.json').write_text(json.dumps(m,indent=2)+'\n')
PY
