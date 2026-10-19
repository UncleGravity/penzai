#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-projection-native/row-benchmark}"
model="${MODEL_BUILD:-$repo/.zig-cache/bonsai2-projection-native/stage2}"
verilator="${VERILATOR:-verilator}"
include="$(dirname "$(dirname "$(command -v "$verilator")")")/share/verilator/include"
link_flags=(-pthread)
if [[ "$(uname -s)" == Darwin ]]; then
 link_flags=(-Wl,-U,__Z15vl_time_stamp64v,-U,__Z13sc_time_stampv -pthread)
fi
mkdir -p "$work"
python3 - "$repo" "$work" "$model" "$here" <<'PY'
from pathlib import Path
import hashlib,json,sys
root,work,model,here=map(Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=json.loads((model/'source-manifest.json').read_text());verification=json.loads((model/'range-verification.json').read_text());assert verification['status']=='PASS'
for n,h in source.items():assert sha(model/'frozen_sources'/n)==h
for n,h in verification['sha256'].items():assert sha(model/n)==h
names=['projection_native/benchmark.cpp','projection_native/tb.cpp','projection_native/run_benchmark.sh','system/fixture.h','dma/axi_fixture.h'];frozen={}
for name in names:
 p=here.parent/name;data=p.read_bytes();dest=work/'frozen_sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);frozen[name]=hashlib.sha256(data).hexdigest()
# New benchmark changes C++ only, and keeps the same already-tested fixture.
for n in ['system/fixture.h','dma/axi_fixture.h']:
 assert frozen[n]==source[str((here.parent/n).relative_to(root))]
artifacts={str(model/n):sha(model/n) for n in ['range-verification.json','source-manifest.json','obj/Vbonsai2_system__ALL.a','obj/verilated.o','obj/verilated_threads.o','obj/Vbonsai2_system.h']}
(work/'input-manifest.json').write_text(json.dumps({'cpp':frozen,'compiled_model':artifacts},indent=2)+'\n')
PY
"${CXX:-/usr/bin/clang++}" -std=c++17 -O2 -I"$model/obj" -I"$include" -I"$include/vltstd" \
 "$work/frozen_sources/projection_native/benchmark.cpp" "$model/obj/Vbonsai2_system__ALL.a" "$model/obj/verilated.o" "$model/obj/verilated_threads.o" \
 "${link_flags[@]}" -o "$work/benchmark" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/benchmark" | tee "$work/results.jsonl"
python3 - "$work" <<'PY'
from pathlib import Path
import hashlib,json,sys
work=Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();m=json.loads((work/'input-manifest.json').read_text())
for n,h in m['cpp'].items():assert sha(work/'frozen_sources'/n)==h
for n,h in m['compiled_model'].items():assert sha(Path(n))==h
rows=[json.loads(x) for x in (work/'results.jsonl').read_text().splitlines() if x.startswith('{')];assert rows[-1]['status']=='PASS';pairs=[]
for a,b in zip(rows[:-1:2],rows[1:-1:2]):
 for field in ['columns','rows','tokens','stalls','weight_bytes','native_requests','native_responses','exact_outputs']:assert a[field]==b[field]
 assert not a['grouped'] and b['grouped'] and a['commands']==a['rows']//16 and b['commands']==1
 pairs.append({k:a[k] for k in ['columns','rows','tokens','stalls','weight_bytes','native_requests']}|{'separate_cycles':a['cycles'],'grouped_cycles':b['cycles'],'speedup':a['cycles']/b['cycles'],'saved_cycles':a['cycles']-b['cycles'],'separate_commands':a['commands'],'grouped_commands':1})
assert len(pairs)==18
report={'status':'PASS','summary':rows[-1],'pairs':pairs,'sha256':{n:sha(work/n) for n in ['input-manifest.json','benchmark','results.jsonl','build.log']},'scope':['Actual frozen stage2 native system, arenas and AXI; synthetic exact integer oracle.','Each pair starts at the same deterministic AXI stall phase.','Cycles include real completion acknowledgement and ready admission, exclude all seeding/readback and deliberate test holds.','No software transport/MMIO staging is modeled; grouped software dispatch savings are additional and unmeasured here.','No resource, timing closure or board speed claim.']}
(work/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':'PASS','comparison':str(work/'comparison.json')}))
PY
