#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-attention-fold/masks}"
baseline="${BASELINE_REV:-0b58e05ab82b6b608b1ed76ce7243d8298ad20a3}"
mkdir -p "$work"
python3 - "$repo" "$here" "$work" "$baseline" <<'PY'
from pathlib import Path
import hashlib,json,subprocess,sys
root,here,work=map(Path,sys.argv[1:4]);revision=sys.argv[4]
commit=subprocess.check_output(['git','-C',str(root),'rev-parse',revision+'^{commit}'],text=True).strip()
names=['fpga/rtl/attention/'+n for n in ['flash_kernel.v','fp_dot.v','fp_axpy8.v','flash_softmax.v','flash_luts.vh']]
names+=['fpga/rtl/lib/'+n for n in ['exp.v','interp.v','fadd.v','fmul.v','cvt.v','reduce.v','recip.v','reduce32_folded.v','fmt.vh']]
names += [str(p.relative_to(root)) for p in [here/'tb.sv',here/'run.sh',here.parent/'attention/monitor.sv']]
manifest={}
for name in names:
 data=(root/name).read_bytes();p=work/'frozen'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);manifest[name]=hashlib.sha256(data).hexdigest()
old=subprocess.check_output(['git','-C',str(root),'show',commit+':fpga/rtl/attention/flash_kernel.v'])
assert old.count(b'module flash_kernel #(')==1 and b'FOLD_QK_REDUCTION32' not in old
(work/'baseline.v').write_bytes(old.replace(b'module flash_kernel #(',b'module flash_kernel_baseline #('))
(work/'source-manifest.json').write_text(json.dumps({'baseline_commit':commit,'baseline_original_sha256':hashlib.sha256(old).hexdigest(),'baseline_transformation':'Module name only: flash_kernel -> flash_kernel_baseline','sources_sha256':manifest},indent=2)+'\n')
PY
frozen="$work/frozen"
test="$frozen/${here#"$repo/"}"
"${VERILATOR:-verilator}" --binary --timing --assert -j 2 -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM \
 --top-module tb --Mdir "$work/obj" -o "$work/sim" \
 -I"$frozen/fpga/rtl" -I"$frozen/fpga/rtl/lib" -I"$frozen/fpga/rtl/attention" \
 "$test/tb.sv" "$work/baseline.v" "$test/../attention/monitor.sv" \
 "$frozen/fpga/rtl/attention/flash_kernel.v" "$frozen/fpga/rtl/attention/fp_dot.v" \
 "$frozen/fpga/rtl/attention/fp_axpy8.v" "$frozen/fpga/rtl/attention/flash_softmax.v" \
 "$frozen/fpga/rtl/lib/exp.v" "$frozen/fpga/rtl/lib/interp.v" "$frozen/fpga/rtl/lib/fadd.v" \
 "$frozen/fpga/rtl/lib/fmul.v" "$frozen/fpga/rtl/lib/cvt.v" "$frozen/fpga/rtl/lib/reduce.v" \
 "$frozen/fpga/rtl/lib/reduce32_folded.v" "$frozen/fpga/rtl/lib/recip.v" >"$work/build.log" 2>&1
"$work/sim" | tee "$work/results.log"
python3 - "$work" <<'PY'
from pathlib import Path
import hashlib,json,sys
w=Path(sys.argv[1]);rows=[json.loads(line) for line in (w/'results.log').read_text().splitlines() if line.startswith('{')]
summary=[r for r in rows if 'passed' in r];assert len(summary)==1 and summary[0]['passed'] and summary[0]['mask_cases']==12 and summary[0]['exact_output_beats']==24576
monitor=[r for r in rows if 'folded_score_launches' in r];assert len(monitor)==1 and monitor[0]['minimum_score_interval']==32
names=['source-manifest.json','baseline.v','results.log','build.log','sim']
m={'passed':True,'result':summary[0],'cases':[r for r in rows if 'mask_mode' in r],'cadence':monitor[0],'source':json.loads((w/'source-manifest.json').read_text()),'artifacts_sha256':{n:hashlib.sha256((w/n).read_bytes()).hexdigest() for n in names}}
(w/'final-manifest.json').write_text(json.dumps(m,indent=2)+'\n')
PY
