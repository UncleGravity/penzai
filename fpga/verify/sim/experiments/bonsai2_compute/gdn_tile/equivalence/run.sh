#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../../.." && pwd)"
[[ $# -le 2 ]] || { echo "usage: $0 [BASELINE_GIT_REV [REAL_VECTORS.hex]]" >&2; exit 2; }
revision="${1:-9120bd8}"
real="${2:-$repo/.zig-cache/bonsai2-gdn-tile-real/vectors.hex}"
[[ -f "$real" ]] || { echo "Missing carried-state vectors; generate them with gdn_tile/run_real.sh first." >&2; exit 2; }
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-gdn-storage-equivalence}"
mkdir -p "$work"
# No maintained duplicate RTL: recover the immutable baseline from Git and
# freeze both tested versions, test helpers and arithmetic leaves per run.
python3 - "$repo" "$here" "$work" "$revision" "$real" <<'PY'
from pathlib import Path
import hashlib,json,subprocess,sys
root,here,work=map(Path,sys.argv[1:4]);revision,real=sys.argv[4:]
rtl='fpga/experiments/bonsai2_compute/gdn_tile.v'
commit=subprocess.check_output(['git','-C',str(root),'rev-parse',revision+'^{commit}'],text=True).strip()
old=subprocess.check_output(['git','-C',str(root),'show',commit+':'+rtl])
new=(root/rtl).read_bytes()
assert old!=new,'Candidate is identical to baseline; no storage change to qualify'
for role,data in [('baseline',old),('candidate',new)]:
    text=data.decode();needle='module bonsai2_gdn_tile #('
    assert text.count(needle)==1
    (work/(role+'.v')).write_text(text.replace(needle,'module bonsai2_gdn_tile_'+role+' #(',1))
paths=[rtl,str((here/'sim.sv').relative_to(root)),str((here/'run.sh').relative_to(root)),
       'fpga/verify/sim/experiments/bonsai2_compute/gdn_tile/tb.cpp',
       'fpga/verify/sim/experiments/bonsai2_compute/gdn_tile/vectors.cpp',
       'fpga/verify/sim/experiments/bonsai2_compute/gdn_tile/vectors.h',
       'fpga/verify/sim/experiments/bonsai2_compute/gdn/oracle.h',
       'host/engine/experimental/bonsai2_arithmetic.h','host/engine/experimental/bonsai2_block.h',
       'fpga/rtl/lib/fadd.v','fpga/rtl/lib/fmul.v']
manifest={'baseline_commit':commit,'baseline_sha256':hashlib.sha256(old).hexdigest(),
          'candidate_sha256':hashlib.sha256(new).hexdigest(),'real_vectors_path':str(Path(real).resolve()),
          'real_vectors_sha256':hashlib.sha256(Path(real).read_bytes()).hexdigest(),'sources':{}}
for name in paths:
    data=(root/name).read_bytes();target=work/'frozen'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    manifest['sources'][name]=hashlib.sha256(data).hexdigest()
(work/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
PY
frozen="$work/frozen"
tile="$frozen/fpga/verify/sim/experiments/bonsai2_compute/gdn_tile"
"${CXX:-/usr/bin/clang++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
 -I"$frozen/host/engine/experimental" "$tile/vectors.cpp" -o "$work/vectors"
"$work/vectors" "$work/vectors.hex" | tee "$work/numeric.json"
for lanes in 4 8; do
 "${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL \
  --Mdir "$work/obj$lanes" --top-module bonsai2_gdn_tile -GLANES="$lanes" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math -DTEST_LANES=$lanes" \
  "$frozen/fpga/verify/sim/experiments/bonsai2_compute/gdn_tile/equivalence/sim.sv" \
  "$work/baseline.v" "$work/candidate.v" "$frozen/fpga/rtl/lib/fmul.v" "$frozen/fpga/rtl/lib/fadd.v" \
  "$tile/tb.cpp" > "$work/verilate$lanes.log" 2>&1 || { cat "$work/verilate$lanes.log" >&2; exit 1; }
 make -C "$work/obj$lanes" -f Vbonsai2_gdn_tile.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" \
  > "$work/build$lanes.log" 2>&1 || { cat "$work/build$lanes.log" >&2; exit 1; }
 "$work/obj$lanes/Vbonsai2_gdn_tile" "$work/vectors.hex" | tee "$work/results$lanes.log"
 "$work/obj$lanes/Vbonsai2_gdn_tile" "$real" --vectors-only | tee "$work/real$lanes.log"
done
python3 - "$work" <<'PY'
from pathlib import Path
import hashlib,json,sys
work=Path(sys.argv[1]);source=json.loads((work/'source-manifest.json').read_text());runs=[]
for lanes in (4,8):
    for kind in ('results','real'):
        path=work/f'{kind}{lanes}.log';rows=[json.loads(line) for line in path.read_text().splitlines() if line.startswith('{')]
        assert len(rows)==1 and rows[0]['status']=='pass' and rows[0]['lanes']==lanes
        row=rows[0];row['kind']=kind;row['log_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();runs.append(row)
        if kind=='real':assert row['vector_rows']==24576 and row['vector_tiles']==3072*(8//lanes)
        else:assert row['negative_cases']>=50 and row['cancellations']==16
binary_hashes={str(p.relative_to(work)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (work/'vectors',work/'obj4/Vbonsai2_gdn_tile',work/'obj8/Vbonsai2_gdn_tile')}
manifest={'passed':True,'contract':'Every public handshake, metadata, payload, attention and status signal compared against frozen baseline every cycle, including reset/clear and held outputs. Existing integer arithmetic oracle also checked.','baseline':source,'runs':runs,'binary_sha256':binary_hashes,'persistent_reference':'Actual layers 0/22, three eight-row head groups, 256 tokens, F32 and per-token F16 round-trip carried state.','limitation':'Directed simulation equivalence, not a formal proof; synthesis RAM inference/resources and board timing qualified separately.'}
(work/'final-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('PASS cycle-and-bit GDN storage equivalence: LANES 4/8, directed lifecycle and 24576 carried-state rows each')
PY
