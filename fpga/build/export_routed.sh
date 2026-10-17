#!/usr/bin/env bash
# Export a new deployable bundle from an existing clean, passing route-only run.
# Usage: PENZAI_FPGA_OUT=<output-root> ./export_routed.sh <parent-run-directory>
set -euo pipefail
[[ $# == 1 ]] || { echo "Usage: $0 <parent-run-directory>" >&2; exit 1; }
PARENT_DIR="$(cd "$1" && pwd)"
cd "$(dirname "$0")"
REPO_ROOT="$(cd ../.. && pwd)"
OUT_ROOT="${PENZAI_FPGA_OUT:?set PENZAI_FPGA_OUT explicitly for exported bundles}"
[[ -f config.env ]] || { echo 'ERROR: missing config.env' >&2; exit 1; }
set -a; source config.env; set +a
: "${VM:?config.env must set VM}"

sha256_file() { shasum -a 256 "$1" | awk '{print $1}'; }
tsv_value() {
  awk -F '\t' -v wanted="$2" '$1 == wanted { value=$2; count++ }
    END { if (count != 1 || value == "") exit 2; print value }' "$1"
}
fail() { echo "ERROR: $*" >&2; exit 1; }
for file in manifest.tsv driver_status.tsv source_files.tsv metrics.tsv routed.dcp; do
  [[ -s "$PARENT_DIR/$file" ]] || fail "missing parent $file"
done
PARENT_MANIFEST="$PARENT_DIR/manifest.tsv"
PARENT_ID="$(tsv_value "$PARENT_MANIFEST" run_id)"
[[ "$PARENT_ID" =~ ^[A-Za-z0-9._-]+$ ]] || fail 'invalid parent run ID'
[[ "$(basename "$PARENT_DIR")" == "$PARENT_ID" ]] || fail 'parent directory/run ID mismatch'
[[ "$(tsv_value "$PARENT_MANIFEST" variant)" == f225 &&
   "$(tsv_value "$PARENT_MANIFEST" build_mode)" == clean &&
   "$(tsv_value "$PARENT_MANIFEST" incremental_active)" == 0 &&
   "$(tsv_value "$PARENT_MANIFEST" build_intent)" == route-only &&
   "$(tsv_value "$PARENT_MANIFEST" status)" == vivado_pass &&
   "$(tsv_value "$PARENT_DIR/driver_status.tsv" driver_exit_code)" == 0 &&
   "$(tsv_value "$PARENT_DIR/driver_status.tsv" host_status)" == complete_route_only ]] ||
  fail 'parent must be a successful clean f225 route-only run'
VM_DIR="$(tsv_value "$PARENT_DIR/driver_status.tsv" vm_dir)"
PARENT_VM_DIR="$(tsv_value "$PARENT_MANIFEST" build_directory)"
[[ "$VM_DIR" =~ ^[A-Za-z0-9._/:-]+$ &&
   "$PARENT_VM_DIR" =~ ^[A-Za-z]:/[A-Za-z0-9._/-]+$ ]] || fail 'unsupported VM directory'
SOURCE_HASH="$(sha256_file "$PARENT_DIR/source_files.tsv")"
[[ "$SOURCE_HASH" == "$(tsv_value "$PARENT_MANIFEST" source_sha256)" ]] || fail 'parent source manifest hash mismatch'
CHECKPOINT_HASH="$(sha256_file "$PARENT_DIR/routed.dcp")"
REMOTE_CHECKPOINT="$PARENT_VM_DIR/out/runs/$PARENT_ID/routed.dcp"
# The fresh gates must use the same verified implementation as the parent.
[[ "$(sha256_file metrics.tcl)" == "$(tsv_value "$PARENT_DIR/source_files.tsv" metrics.tcl)" ]] ||
  fail 'metrics.tcl differs from the parent gate implementation'

SSH_ARGS=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10)
if [[ -n "${PENZAI_SSH_IDENTITY:-}" ]]; then
  [[ -r "$PENZAI_SSH_IDENTITY" ]] || fail 'SSH identity is not readable'
  SSH_ARGS+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY")
fi
remote_hash() {
  ssh -n "${SSH_ARGS[@]}" "$VM" "powershell.exe -NoProfile -NonInteractive -Command \"(Get-FileHash -Algorithm SHA256 -LiteralPath '$1').Hash.ToLowerInvariant()\"" | tr -d '\r'
}
[[ "$(remote_hash "$REMOTE_CHECKPOINT")" == "$CHECKPOINT_HASH" ]] || fail 'VM checkpoint hash mismatch'
GIT_COMMIT="$(tsv_value "$PARENT_MANIFEST" git_commit)"
GIT_DIRTY="$(tsv_value "$PARENT_MANIFEST" git_dirty)"
[[ "$GIT_COMMIT" =~ ^[0-9a-f]{7,40}$ && "$GIT_DIRTY" =~ ^[01]$ ]] || fail 'invalid parent Git identity'
DIRTY_TAG=''
[[ "$GIT_DIRTY" == 0 ]] || DIRTY_TAG=-dirty
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-${GIT_COMMIT}${DIRTY_TAG}-f225-clean-export"
LOCAL_RUN_DIR="$OUT_ROOT/runs/$RUN_ID"
REMOTE_RUN_DIR="$VM_DIR/out/runs/$RUN_ID"
[[ ! -e "$LOCAL_RUN_DIR" && "$RUN_ID" != "$PARENT_ID" ]] || fail 'export run already exists'
mkdir -p "$LOCAL_RUN_DIR"
status_written=0
write_status() {
  local code="$1" status="$2" result=FAIL
  [[ "$code" != 0 ]] || result=PASS
  printf 'key\tvalue\ndriver_exit_code\t%s\nhost_status\t%s\nbuild_intent\tbitstream-export\nvm_dir\t%s\n' \
    "$code" "$status" "$VM_DIR" > "$LOCAL_RUN_DIR/driver_status.tsv"
  {
    printf 'FPGA_RUN %s\ndriver_exit_code=%s host_status=%s build_intent=bitstream-export\n' "$result" "$code" "$status"
    [[ ! -f "$LOCAL_RUN_DIR/vivado_summary.txt" ]] || cat "$LOCAL_RUN_DIR/vivado_summary.txt"
  } > "$LOCAL_RUN_DIR/summary.txt"
  status_written=1
}
trap 'code=$?; if [[ "$status_written" == 0 ]]; then (( code != 0 )) || code=1; write_status "$code" export_incomplete; fi' EXIT
cp "$PARENT_DIR/source_files.tsv" "$LOCAL_RUN_DIR/source_files.tsv"
for file in manifest driver_status metrics; do
  cp "$PARENT_DIR/$file.tsv" "$LOCAL_RUN_DIR/parent_$file.tsv"
done
printf 'path\tsha256\n' > "$LOCAL_RUN_DIR/export_source_files.tsv"
for file in export_routed.sh export_routed.bat export_routed.tcl metrics.tcl; do
  cp "$file" "$LOCAL_RUN_DIR/$file"
  printf '%s\t%s\n' "$file" "$(sha256_file "$file")" >> "$LOCAL_RUN_DIR/export_source_files.tsv"
done
EXPORT_HASH="$(sha256_file "$LOCAL_RUN_DIR/export_source_files.tsv")"
{
  printf 'key\tvalue\nrun_id\t%s\nbuild_intent\tbitstream-export\ngeneration_mode\trouted_checkpoint_export\n' "$RUN_ID"
  printf 'parent_run_id\t%s\nparent_checkpoint\t%s\nparent_checkpoint_sha256\t%s\n' "$PARENT_ID" "$REMOTE_CHECKPOINT" "$CHECKPOINT_HASH"
  printf 'parent_source_sha256\t%s\nexport_source_sha256\t%s\n' "$SOURCE_HASH" "$EXPORT_HASH"
  for file in manifest driver_status metrics; do
    printf 'parent_%s_sha256\t%s\n' "$file" "$(sha256_file "$PARENT_DIR/$file.tsv")"
  done
} > "$LOCAL_RUN_DIR/export_metadata.tsv"
# Exact transferred input closure is checked before running any export code.
input_hashes() {
  for file in "$LOCAL_RUN_DIR"/*; do
    printf '%s\t%s\n' "$(basename "$file")" "$(sha256_file "$file")"
  done | LC_ALL=C sort
}
EXPECTED_HASHES="$(input_hashes)"
ssh -n "${SSH_ARGS[@]}" "$VM" "if exist \"$REMOTE_RUN_DIR\" (exit /b 1) else (mkdir \"$REMOTE_RUN_DIR\")"
scp "${SSH_ARGS[@]}" "$LOCAL_RUN_DIR"/* "$VM:$REMOTE_RUN_DIR/"
REMOTE_HASHES="$(ssh -n "${SSH_ARGS[@]}" "$VM" "powershell.exe -NoProfile -NonInteractive -Command \"Get-ChildItem '$REMOTE_RUN_DIR' -File | ForEach-Object { Write-Output (\$_.Name + [char]9 + (Get-FileHash -Algorithm SHA256 \$_.FullName).Hash.ToLowerInvariant()) }\"" | tr -d '\r' | LC_ALL=C sort)"
[[ "$REMOTE_HASHES" == "$EXPECTED_HASHES" ]] || fail 'export input transfer hash mismatch'
echo "== export routed checkpoint parent=$PARENT_ID run=$RUN_ID =="
set +e
ssh -n "${SSH_ARGS[@]}" "$VM" "cd $REMOTE_RUN_DIR && export_routed.bat"
build_status=$?
set -e
scp "${SSH_ARGS[@]}" "$VM:$REMOTE_RUN_DIR/*" "$LOCAL_RUN_DIR/" 2>/dev/null || true
for file in "$LOCAL_RUN_DIR"/*.tsv "$LOCAL_RUN_DIR"/*.txt "$LOCAL_RUN_DIR"/*.rpt "$LOCAL_RUN_DIR"/*.log; do
  [[ -f "$file" ]] || continue
  tr -d '\r' < "$file" > "$file.lf"
  mv "$file.lf" "$file"
done
[[ ! -f "$LOCAL_RUN_DIR/summary.txt" ]] || mv "$LOCAL_RUN_DIR/summary.txt" "$LOCAL_RUN_DIR/vivado_summary.txt"
if (( build_status != 0 )); then
  write_status "$build_status" remote_export_failed
  fail "export failed; diagnostics: $LOCAL_RUN_DIR"
fi
[[ "$(tsv_value "$LOCAL_RUN_DIR/manifest.tsv" status)" == vivado_pass &&
   "$(tsv_value "$LOCAL_RUN_DIR/manifest.tsv" run_id)" == "$RUN_ID" &&
   "$(tsv_value "$LOCAL_RUN_DIR/manifest.tsv" build_intent)" == bitstream-export &&
   "$(tsv_value "$LOCAL_RUN_DIR/manifest.tsv" source_sha256)" == "$SOURCE_HASH" &&
   "$(tsv_value "$LOCAL_RUN_DIR/manifest.tsv" parent_checkpoint_sha256)" == "$CHECKPOINT_HASH" &&
   "$(tsv_value "$LOCAL_RUN_DIR/manifest.tsv" export_source_sha256)" == "$EXPORT_HASH" ]] || fail 'invalid exported manifest'
printf 'path\tsha256\n' > "$LOCAL_RUN_DIR/artifact_hashes.tsv"
for ext in bit bit.bin; do
  file="penzai-f225.$ext"
  [[ -s "$LOCAL_RUN_DIR/$file" ]] || fail "missing exported $file"
  digest="$(sha256_file "$LOCAL_RUN_DIR/$file")"
  [[ "$digest" == "$(remote_hash "$PARENT_VM_DIR/out/runs/$RUN_ID/$file")" ]] || fail "exported $file hash mismatch"
  printf '%s\t%s\n' "$file" "$digest" >> "$LOCAL_RUN_DIR/artifact_hashes.tsv"
done
[[ "$(remote_hash "$REMOTE_CHECKPOINT")" == "$CHECKPOINT_HASH" ]] || fail 'parent checkpoint changed during export'
for ext in bit bit.bin; do cp "$LOCAL_RUN_DIR/penzai-f225.$ext" "$OUT_ROOT/penzai-f225.$ext"; done
write_status 0 complete
ln -sfn "runs/$RUN_ID" "$OUT_ROOT/latest"
echo "Export complete: $LOCAL_RUN_DIR"
cat "$LOCAL_RUN_DIR/artifact_hashes.tsv"
