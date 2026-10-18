#!/usr/bin/env bash
# Isolated placement/routing measurement (no bitstream) on the configured Windows VM.
# SOURCE_ROOT may be the repository or a previously frozen source snapshot.
set -euo pipefail

# Parse the entire long-running body before execution. The final exit avoids
# rereading this file after an SSH call if the working copy changes mid-run.
main() {
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
if [[ $# -lt 3 || $# -gt 7 ]]; then
  echo "usage: $0 SOURCE_ROOT OUT_DIR VARIANT [CLOCK_TARGET_NS] [CLOCK_SITE] [RESUME_RUN_DIR] [preconstraint|routed]" >&2
  exit 2
fi
source_root="$(cd "$1" && pwd)"
run_id="bonsai2-route-$(date -u +%Y%m%dT%H%M%SZ)-$$"
out_dir="$2"
variant="$3"
clock_site="${5:-auto}"
period="${4:-4.444}"
resume_run="${6:-}"
resume_stage="${7:-preconstraint}"
[[ "$resume_stage" =~ ^(preconstraint|routed)$ ]] || { echo "ERROR: invalid resume stage" >&2; exit 2; }
[[ "$variant" =~ ^(baseline|combined|tile|fast)$ && "$period" =~ ^[0-9]+([.][0-9]+)?$ && "$clock_site" =~ ^(auto|BUFGCE_X[0-9]+Y[0-9]+)$ ]] || {
  echo "ERROR: invalid variant, clock target or clock site" >&2; exit 2;
}
test ! -e "$out_dir/snapshot" || { echo "ERROR: output snapshot already exists" >&2; exit 2; }
mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
config="$repo/fpga/build/config.env"
test -f "$config" || { echo "ERROR: missing $config" >&2; exit 1; }
source "$config"
: "${VM:?config.env must set VM}"
VM_OOC="${VM_OOC:-penzai-ooc}"
[[ "$VM_OOC" =~ ^[A-Za-z0-9._/-]+$ ]] || { echo "ERROR: unsupported VM_OOC path" >&2; exit 2; }
ssh_bin="${PENZAI_SSH_BIN:-/usr/bin/ssh}"
scp_bin="${PENZAI_SCP_BIN:-/usr/bin/scp}"
ssh_args=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10)
if [[ -n "${PENZAI_SSH_IDENTITY:-}" ]]; then
  test -r "$PENZAI_SSH_IDENTITY" || { echo "ERROR: unreadable SSH identity" >&2; exit 2; }
  ssh_args+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY")
fi

# Freeze content before remote execution. Preserve repository paths to avoid
# collisions such as the production and experimental engine modules.
python3 - "$source_root" "$here" "$out_dir" "$resume_run" "$variant" "$period" "$resume_stage" <<'PY'
import hashlib,json,sys
from pathlib import Path
source,driver,out=map(Path,sys.argv[1:4])
snapshot=out/'snapshot'
paths=[line.strip() for line in (driver/'sources.f').read_text().splitlines() if line.strip() and not line.startswith('#')]
paths += ['fpga/experiments/bonsai2_compute/fwht512_tile.v',
          'fpga/experiments/bonsai2_bounded/scratch_fast.v',
          'fpga/verify/qor/vivado_ooc/bonsai2_compute/scratch_memory.sv',
          'fpga/verify/qor/vivado_ooc/bonsai2_compute/integrated.sv']
rows=[]
for raw in paths:
    data=(source/raw).read_bytes(); dest=snapshot/raw
    dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(data)
    rows.append({'path':raw,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
(snapshot/'ooc_sources.f').write_text('\n'.join(paths)+'\n')
for name in ['route.tcl','route.bat','sources.f','route_remote.sh']:
    data=(driver/name).read_bytes(); (out/name).write_bytes(data)
    rows.append({'path':'driver/'+name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
(out/'resolved_sources.json').write_text(json.dumps(rows,indent=2)+'\n')
if sys.argv[4]:
    import csv, shutil
    previous=Path(sys.argv[4]).resolve()
    old=json.loads((previous/'resolved_sources.json').read_text())
    rtl=lambda items: {r['path']:r['sha256'] for r in items if not r['path'].startswith('driver/')}
    assert rtl(old)==rtl(rows), 'resume RTL mismatch'
    state=dict(csv.reader((previous/'driver_status.tsv').read_text().splitlines()[1:],delimiter='\t'))
    assert state['variant']==sys.argv[5] and float(state['clock_target_ns'])==float(sys.argv[6]), 'resume configuration mismatch'
    checkpoint=previous/('result/routed.dcp' if sys.argv[7]=='routed' else 'result/preconstraint_synthesized.dcp')
    if sys.argv[7]=='routed':
        shutil.copyfile(previous/'result/metrics.tsv',out/'resume_metrics.tsv')
        (out/'result').mkdir()
        for report in (previous/'result').iterdir():
            if report.is_file() and report.suffix in {'.rpt','.tsv','.xdc'}:
                shutil.copyfile(report,out/'result'/report.name)
    shutil.copyfile(checkpoint,out/'resume.dcp')
    provenance={'previous_run':str(previous),'previous_remote':state['remote_dir'],
                'previous_exit_code':state['exit_code'],'checkpoint':str(checkpoint),
                'resume_stage':sys.argv[7],
                'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                'previous_manifest_sha256':hashlib.sha256((previous/'resolved_sources.json').read_bytes()).hexdigest(),
                'previous_log_sha256':hashlib.sha256((previous/'driver.log').read_bytes()).hexdigest(),
                'reason':'Reuse completed implementation work for corrected context or reporting; RTL unchanged, previous attempt retained.'}
    if sys.argv[7]=='routed':
        provenance['inherited_reports']=[{'path':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted((out/'result').iterdir())]
        provenance['resume_metrics_sha256']=hashlib.sha256((out/'resume_metrics.tsv').read_bytes()).hexdigest()
    if (previous/'resume_provenance.json').exists():
        provenance['previous_resume_provenance_sha256']=hashlib.sha256((previous/'resume_provenance.json').read_bytes()).hexdigest()
    (out/'resume_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
PY
remote_dir="$VM_OOC/$run_id"
remote_dir_win="${remote_dir//\//\\}"
printf 'key\tvalue\nremote\t%s\nremote_dir\t%s\nintent\troute_only\nvariant\t%s\nclock_target_ns\t%s\nclock_site_requested\t%s\n' \
  "$VM" "$remote_dir" "$variant" "$period" "$clock_site" > "$out_dir/driver_status.tsv"
echo "==> isolated route: $VM:$remote_dir variant=$variant"
"$ssh_bin" "${ssh_args[@]}" "$VM" "if not exist $VM_OOC mkdir $VM_OOC"
"$ssh_bin" "${ssh_args[@]}" "$VM" "if exist $remote_dir_win (exit /b 1) else (mkdir $remote_dir_win)"
"$scp_bin" "${ssh_args[@]}" -r "$out_dir/snapshot" "$VM:$remote_dir/"
"$scp_bin" "${ssh_args[@]}" "$out_dir/route.tcl" "$out_dir/route.bat" "$VM:$remote_dir/"
resume_arg=""
if [[ -n "$resume_run" ]]; then
  "$scp_bin" "${ssh_args[@]}" "$out_dir/resume.dcp" "$VM:$remote_dir/"
  resume_arg="resume.dcp"
  if [[ "$resume_stage" == routed ]]; then
    "$scp_bin" "${ssh_args[@]}" "$out_dir/resume_metrics.tsv" "$VM:$remote_dir/"
    "$scp_bin" "${ssh_args[@]}" -r "$out_dir/result" "$VM:$remote_dir/"
  fi
fi
set +e
"$ssh_bin" "${ssh_args[@]}" "$VM" \
  "cd $remote_dir && route.bat snapshot result $variant $period $clock_site \"$resume_arg\" $resume_stage" > "$out_dir/driver.log" 2>&1
status=$?
set -e
"$scp_bin" "${ssh_args[@]}" -r "$VM:$remote_dir/result" "$out_dir/" 2>/dev/null || true
"$scp_bin" "${ssh_args[@]}" "$VM:$remote_dir/vivado.log" "$out_dir/" 2>/dev/null || true
python3 - "$out_dir" <<'PY'
import sys
from pathlib import Path
for p in Path(sys.argv[1]).rglob('*'):
    if p.is_file() and p.suffix in {'.log','.rpt','.tsv','.txt'}:
        data=p.read_bytes(); p.write_bytes(data.replace(b'\r\n',b'\n'))
PY
printf 'exit_code\t%s\n' "$status" >> "$out_dir/driver_status.tsv"
if (( status != 0 )); then tail -100 "$out_dir/driver.log" >&2; exit "$status"; fi
cat "$out_dir/result/metrics.tsv"
exit 0
}
main "$@"
