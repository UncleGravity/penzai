#!/usr/bin/env bash
# Explicit experimental build. Never changes/deploys the production bitstream.
set -euo pipefail
main() {
  local here repo out intent mhz resume config vm_root remote win_remote status
  here="$(cd "$(dirname "$0")" && pwd)"
  repo="$(cd "$here/../../.." && pwd)"
  if [[ $# -lt 1 || $# -gt 4 ]]; then
    echo "usage: $0 OUT_DIR [route-only|bitstream] [MHz] [PREVIOUS_ROUTED_RUN]" >&2
    exit 2
  fi
  out="$1"; intent="${2:-route-only}"; mhz="${3:-225}"; resume="${4:-}"
  [[ "$intent" =~ ^(route-only|bitstream)$ && "$mhz" =~ ^[0-9]+$ ]] || { echo 'Invalid build options' >&2; exit 2; }
  [[ ! -e "$out/snapshot" ]] || { echo 'Output snapshot already exists' >&2; exit 2; }
  mkdir -p "$out"; out="$(cd "$out" && pwd)"
  python3 - "$repo" "$here" "$out" "$resume" "$intent" "$mhz" <<'PY'
import hashlib,json,shutil,sys
from pathlib import Path
root,driver,out=map(Path,sys.argv[1:4]); rows=[]; rtl=[]
def copy(source,dest):
    data=source.read_bytes(); target=out/dest; target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    rows.append({'path':dest,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
for line in (driver/'sources.f').read_text().splitlines():
    name=line.strip()
    if not name or name.startswith('#'):continue
    p=Path(name)
    assert not p.is_absolute() and '..' not in p.parts and '.' not in p.parts and not any(c.isspace() for c in name),name
    assert p.suffix in {'.v','.sv','.vh'} and name not in rtl,name
    rtl.append(name);copy(root/name,'snapshot/'+name)
copy(driver/'sources.f','snapshot/sources.f')
for name in ['build.tcl','build.bat','build_remote.sh','verify_sources.ps1']:copy(driver/name,name)
(out/'resolved_sources.json').write_text(json.dumps(rows,indent=2)+'\n')
(out/'request.json').write_text(json.dumps({'intent':sys.argv[5],'requested_mhz':int(sys.argv[6]),'part':'xck26-sfvc784-2LV-c','board':'KR260','public_top':'bonsai2_top','source_sha256':hashlib.sha256((out/'resolved_sources.json').read_bytes()).hexdigest()},indent=2)+'\n')
if sys.argv[4]:
    old=Path(sys.argv[4]).resolve(); oldrows=json.loads((old/'resolved_sources.json').read_text())
    sources=lambda items:{r['path']:r['sha256'] for r in items if r['path'].startswith('snapshot/')}
    assert sources(oldrows)==sources(rows),'Routed resume source mismatch'
    assert json.loads((old/'request.json').read_text())['requested_mhz']==int(sys.argv[6]),'Routed resume frequency mismatch'
    checkpoint=old/'result/routed.dcp';shutil.copyfile(checkpoint,out/'resume.dcp')
    provenance={'previous_run':str(old),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'previous_sources_sha256':hashlib.sha256((old/'resolved_sources.json').read_bytes()).hexdigest(),'previous_driver_log_sha256':hashlib.sha256((old/'driver.log').read_bytes()).hexdigest(),'purpose':'Report recovery or bitstream generation from identical routed hardware'}
    (out/'resume_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
PY
  if [[ "${BONSAI2_SNAPSHOT_ONLY:-0}" == 1 ]]; then echo "Snapshot ready: $out"; return; fi
  config="$repo/fpga/build/config.env"; test -f "$config" || { echo "Missing $config" >&2; exit 1; }
  source "$config"; : "${VM:?config.env must define VM}"
  vm_root="${VM_OOC:-penzai-ooc}"
  [[ "$vm_root" =~ ^[A-Za-z0-9._/-]+$ ]] || { echo 'Unsafe VM_OOC path' >&2; exit 2; }
  remote="$vm_root/bonsai2-board-$(date -u +%Y%m%dT%H%M%SZ)-$$"; win_remote="${remote//\//\\}"
  local ssh_bin="${PENZAI_SSH_BIN:-/usr/bin/ssh}" scp_bin="${PENZAI_SCP_BIN:-/usr/bin/scp}"
  local -a ssh_args=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10)
  if [[ -n "${PENZAI_SSH_IDENTITY:-}" ]]; then ssh_args+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY"); fi
  printf 'key\tvalue\nremote\t%s\nremote_dir\t%s\nintent\t%s\nrequested_mhz\t%s\n' "$VM" "$remote" "$intent" "$mhz" > "$out/driver_status.tsv"
  "$ssh_bin" "${ssh_args[@]}" "$VM" "if not exist $vm_root mkdir $vm_root"
  "$ssh_bin" "${ssh_args[@]}" "$VM" "if exist $win_remote (exit /b 1) else (mkdir $win_remote)"
  "$scp_bin" "${ssh_args[@]}" -r "$out/snapshot" "$VM:$remote/"
  "$scp_bin" "${ssh_args[@]}" "$out/build.tcl" "$out/build.bat" "$out/build_remote.sh" "$out/verify_sources.ps1" "$out/resolved_sources.json" "$VM:$remote/"
  local checkpoint=""
  if [[ -n "$resume" ]]; then checkpoint=resume.dcp; "$scp_bin" "${ssh_args[@]}" "$out/resume.dcp" "$VM:$remote/"; fi
  "$ssh_bin" "${ssh_args[@]}" "$VM" "cd $remote && powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File verify_sources.ps1" > "$out/remote_sources.log"
  set +e
  "$ssh_bin" "${ssh_args[@]}" "$VM" "cd $remote && build.bat $mhz $intent \"$checkpoint\"" > "$out/driver.log" 2>&1
  status=$?
  set -e
  printf 'exit_code\t%s\n' "$status" >> "$out/driver_status.tsv"
  "$scp_bin" "${ssh_args[@]}" -r "$VM:$remote/result" "$out/" 2>/dev/null || true
  "$scp_bin" "${ssh_args[@]}" "$VM:$remote/vivado.log" "$VM:$remote/vivado.jou" "$out/" 2>/dev/null || true
  local stage
  for stage in design_1_engine_0_synth_1 synth_1 impl_1; do
    "$scp_bin" "${ssh_args[@]}" "$VM:$remote/bonsai2_board/bonsai2_board.runs/$stage/runme.log" "$out/$stage.log" 2>/dev/null || true
  done
  if [[ "$status" != 0 ]]; then echo "Build failed; preserved reports: $out" >&2; return "$status"; fi
  test -f "$out/result/metrics.tsv" && test -f "$out/result/routed.dcp"
  if [[ "$intent" == bitstream ]]; then test -f "$out/result/bonsai2-f$mhz.bit.bin"; fi
  echo "Experimental board $intent complete: $out"
}
main "$@"
exit $?
