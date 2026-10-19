#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
test_source="${BONSAI2_NATIVE_SOURCE:-tb.cpp}"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-projection-native/stage1}"
baseline="${BASELINE_BUILD:-$repo/.zig-cache/bonsai2-attention-fold/system}"
mkdir -p "$work"
python3 - "$repo" "$work" "$here" <<'PY'
from pathlib import Path
import hashlib,json,sys,os
root,work,here=map(Path,sys.argv[1:]); names=(here.parent/'system/sources.f').read_text().splitlines()
names += [str((here/n).relative_to(root)) for n in ['run.sh','wrap.py','tb.cpp','range.cpp']]
names += [str((here.parent/n).relative_to(root)) for n in ['system/sources.f','system/fixture.h','dma/axi_fixture.h']]
names += ['fpga/experiments/bonsai2_compute/nonlinear_coeffs.vh','fpga/rtl/lib/fmt.vh','fpga/rtl/attention/flash_luts.vh']
manifest={}
for name in names:
 source=Path(os.environ.get('RTL_SNAPSHOT',str(root)))/name if Path(name).suffix in {'.v','.sv','.vh'} else root/name
 data=source.read_bytes();dest=work/'frozen_sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);manifest[name]=hashlib.sha256(data).hexdigest()
(work/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
PY
frozen="$work/frozen_sources"
localtest="$frozen/fpga/verify/sim/experiments/bonsai2_compute/projection_native"
python3 "$localtest/wrap.py" "$frozen/fpga/experiments/bonsai2_compute/system.sv" "$work/native_sim.sv"
sources=()
while IFS= read -r source; do
 if [[ "$source" == fpga/experiments/bonsai2_compute/system.sv ]]; then sources+=("$work/native_sim.sv"); else sources+=("$frozen/$source"); fi
done < "$frozen/fpga/verify/sim/experiments/bonsai2_compute/system/sources.f"
verilator="${VERILATOR:-verilator}"
"$verilator" --cc --exe --assert -Wall -Wno-fatal \
 -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PROCASSINIT \
 -I"$frozen/fpga/rtl/lib" -I"$frozen/fpga/rtl/vector" -I"$frozen/fpga/rtl/attention" -I"$frozen/fpga/experiments/bonsai2_compute" \
 --top-module bonsai2_projection_native_sim --prefix Vbonsai2_system --Mdir "$work/obj" \
 -CFLAGS '-std=c++17 -O2' "${sources[@]}" "$localtest/$test_source" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_system.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { tail -80 "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_system" | tee "$work/native-results.jsonl"
if [[ "$test_source" == range.cpp ]]; then
python3 - "$work" <<'PY_RANGE'
from pathlib import Path
import hashlib,json,re,sys
work=Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();manifest=json.loads((work/'source-manifest.json').read_text())
for n,h in manifest.items():assert sha(work/'frozen_sources'/n)==h
actual=[]
for line in (work/'obj/Vbonsai2_system__verFiles.dat').read_text().splitlines():
 if not line.startswith('S'):continue
 p=Path(re.findall(r'"([^"]+)"',line)[-1]).resolve()
 if p.suffix not in {'.v','.sv','.vh'}:continue
 if p==(work/'native_sim.sv').resolve():actual.append(str(p));continue
 if p.name=='verilated_std.sv' and '/share/verilator/include/' in str(p):continue
 n=str(p.relative_to((work/'frozen_sources').resolve()));assert n in manifest;actual.append(n)
records=[json.loads(x) for x in (work/'native-results.jsonl').read_text().splitlines() if x.startswith('{')];assert records[-1]['status']=='PASS'
report={'status':'PASS','summary':records[-1],'cases':records[:-1],'actual_rtl':actual,'sha256':{n:sha(work/n) for n in ['source-manifest.json','native_sim.sv','native-results.jsonl','obj/Vbonsai2_system']},'limits':['Synthetic exact integer oracle and actual arenas/AXI.','No timing, resource, model quality or board throughput claim.']}
(work/'range-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':'PASS','report':str(work/'range-verification.json')}))
PY_RANGE
exit 0
fi
# Link the same synthetic oracle and canary workload to the previously frozen
# pre-native archive. Its RTL is never rebuilt or altered by this comparison.
include="$(dirname "$(dirname "$(command -v "$verilator")")")/share/verilator/include"
link_flags=(-pthread)
if [[ "$(uname -s)" == Darwin ]]; then
 link_flags=(-Wl,-U,__Z15vl_time_stamp64v,-U,__Z13sc_time_stampv -pthread)
fi
"${CXX:-/usr/bin/clang++}" -std=c++17 -O2 -DBONSAI2_BASELINE -I"$baseline/obj" -I"$include" -I"$include/vltstd" \
 "$localtest/tb.cpp" "$baseline/obj/Vbonsai2_system__ALL.a" "$baseline/obj/verilated.o" "$baseline/obj/verilated_threads.o" \
 "${link_flags[@]}" -o "$work/baseline" > "$work/baseline-build.log" 2>&1 || { cat "$work/baseline-build.log" >&2; exit 1; }
"$work/baseline" | tee "$work/baseline-results.jsonl"
python3 - "$work" "$baseline" <<'PY'
from pathlib import Path
import hashlib,json,re,sys,subprocess
work,baseline=map(Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((work/'source-manifest.json').read_text())
for name,h in manifest.items():assert sha(work/'frozen_sources'/name)==h
actual=[]
for line in (work/'obj/Vbonsai2_system__verFiles.dat').read_text().splitlines():
 if not line.startswith('S'):continue
 p=Path(re.findall(r'"([^"]+)"',line)[-1]).resolve()
 if p.suffix not in {'.v','.sv','.vh'}:continue
 if p== (work/'native_sim.sv').resolve():actual.append({'path':str(p),'sha256':sha(p)});continue
 if p.name=='verilated_std.sv' and '/share/verilator/include/' in str(p):continue
 name=str(p.relative_to((work/'frozen_sources').resolve()));assert name in manifest
 actual.append({'path':name,'sha256':sha(p)})
baseline_manifest=json.loads((baseline/'source-manifest.json').read_text())
baseline_rtl={}
for name,h in baseline_manifest.items():
 if Path(name).suffix in {'.v','.sv','.vh'}:
  assert sha(baseline/'frozen_sources'/name)==h
  assert hashlib.sha256(subprocess.check_output(['git','show','999c4a9:'+name])).hexdigest()==h
  baseline_rtl[name]=h
changes=[name for name,h in baseline_rtl.items() if manifest[name]!=h]
assert sorted(changes)==sorted('fpga/experiments/bonsai2_compute/'+n for n in ['projection.v','engine.sv','services.sv','memory.v','system.sv']),changes
a=[json.loads(x) for x in (work/'native-results.jsonl').read_text().splitlines() if x.startswith('{')]
b=[json.loads(x) for x in (work/'baseline-results.jsonl').read_text().splitlines() if x.startswith('{')]
assert a[-1]['status']==b[-1]['status']=='PASS'
rows=[]
for x,y in zip(a[:32],b[:32]):
 for k in ['columns','tokens','view','stalls','weight_bytes','exact_outputs']:assert x[k]==y[k]
 rows.append({**x,'baseline_cycles':y['cycles'],'speedup':y['cycles']/x['cycles']})
files=['source-manifest.json','native_sim.sv','native-results.jsonl','baseline-results.jsonl','obj/Vbonsai2_system','baseline']
report={'status':'PASS','cases':rows,'native_summary':a[-1],'baseline_summary':b[-1], 'actual_rtl':actual,'baseline_matches_commit':'999c4a9','baseline_rtl':baseline_rtl,'changed_rtl':changes,'sha256':{n:sha(work/n) for n in files},'baseline_artifacts':{str(baseline/n):sha(baseline/n) for n in ['source-manifest.json','obj/Vbonsai2_system__ALL.a','obj/verilated.o','obj/verilated_threads.o']},'limits':['Synthetic varied weights and activations with exact integer oracle; not official model quality.','Cycle measurements exclude seeding/readback and include identical launch/completion boundary.','Stalls are deterministic AXI backpressure; directed native holds separately test ownership.','No synthesis, timing or board throughput claim.']}
(work/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':'PASS','comparison':str(work/'comparison.json')}))
PY
