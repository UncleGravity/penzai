#!/usr/bin/env bash
# Isolated synthesis-only resource measurement on the configured Windows VM.
# SOURCE_ROOT may be the repository or a previously frozen source snapshot.
set -euo pipefail

# Parse the entire long-running body before execution. The final exit avoids
# rereading this file after an SSH call if the working copy changes mid-run.
main() {
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
if [[ $# -lt 1 || $# -gt 4 ]]; then
  echo "usage: $0 SOURCE_ROOT [OUT_DIR] [TARGETS_CSV] [CLOCK_TARGET_NS]" >&2
  exit 2
fi
source_root="$(cd "$1" && pwd)"
run_id="bonsai2-synth-$(date -u +%Y%m%dT%H%M%SZ)-$$"
out_dir="${2:-$repo/.zig-cache/bonsai2-resource/$run_id}"
targets="${3:-norm,fwht,pack,projection,compute,adapter,arenas,scratch_memory}"
period="${4:-4.444}"
[[ "$targets" =~ ^[a-z0-9_,]+$ && "$period" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
  echo "ERROR: invalid target list or clock target" >&2; exit 2;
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
python3 - "$source_root" "$here" "$out_dir" "$targets" <<'PY'
import hashlib,json,sys
from pathlib import Path
source,driver,out=map(Path,sys.argv[1:4]); targets=sys.argv[4].split(',')
snapshot=out/'snapshot'
paths=[line.strip() for line in (driver/'sources.f').read_text().splitlines() if line.strip() and not line.startswith('#')]
optional=['fpga/experiments/bonsai2_compute/fwht512_tile.v','fpga/experiments/bonsai2_bounded/scratch_fast.v']
for raw in optional:
    if (source/raw).exists(): paths.append(raw)
if any(t in targets for t in ['fwht_tile','compute_tile']) and optional[0] not in paths:
    raise SystemExit('missing FWHT tile source')
if any(t in targets for t in ['adapter_fast','scratch_memory_fast']) and optional[1] not in paths:
    raise SystemExit('missing fast adapter source')
rows=[]
for raw in paths:
    data=(source/raw).read_bytes(); dest=snapshot/raw
    dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(data)
    rows.append({'path':raw,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
wrapper='measurement/scratch_memory.sv'
data=(driver/'scratch_memory.sv').read_bytes(); dest=snapshot/wrapper
dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(data)
paths.append(wrapper)
rows.append({'path':wrapper,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
(snapshot/'ooc_sources.f').write_text('\n'.join(paths)+'\n')
for name in ['synth.tcl','synth.bat','sources.f','run_remote.sh']:
    data=(driver/name).read_bytes(); (out/name).write_bytes(data)
    rows.append({'path':'driver/'+name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
(out/'resolved_sources.json').write_text(json.dumps(rows,indent=2)+'\n')
PY
remote_dir="$VM_OOC/$run_id"
remote_dir_win="${remote_dir//\//\\}"
printf 'key\tvalue\nremote\t%s\nremote_dir\t%s\nintent\tsynthesis_only\ntargets\t%s\nclock_target_ns\t%s\n' \
  "$VM" "$remote_dir" "$targets" "$period" > "$out_dir/driver_status.tsv"
echo "==> isolated synthesis: $VM:$remote_dir targets=$targets"
"$ssh_bin" "${ssh_args[@]}" "$VM" "if not exist $VM_OOC mkdir $VM_OOC"
"$ssh_bin" "${ssh_args[@]}" "$VM" "if exist $remote_dir_win (exit /b 1) else (mkdir $remote_dir_win)"
"$scp_bin" "${ssh_args[@]}" -r "$out_dir/snapshot" "$VM:$remote_dir/"
"$scp_bin" "${ssh_args[@]}" "$out_dir/synth.tcl" "$out_dir/synth.bat" "$VM:$remote_dir/"
set +e
"$ssh_bin" "${ssh_args[@]}" "$VM" \
  "cd $remote_dir && synth.bat snapshot result \"$targets\" $period" > "$out_dir/driver.log" 2>&1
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
cat "$out_dir/result/summary.tsv"
exit 0
}
main "$@"
