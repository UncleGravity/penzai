#!/usr/bin/env bash
# Build the KR260 engine on the Vivado VM. See README.md for configuration.
# Usage: ./build.sh [f<MHz>] [--incremental] [--route-only]

set -euo pipefail
cd "$(dirname "$0")"

normalize_text_dir() {
  local dir="$1" file tmp
  for file in "$dir"/*; do
    [[ -f "$file" ]] || continue
    case "$file" in
      *.bif|*.log|*.rpt|*.tsv|*.txt|*.xdc)
        tmp="${file}.lf.$$"
        LC_ALL=C tr -d '\r' < "$file" > "$tmp"
        mv "$tmp" "$file"
        ;;
    esac
  done
}

write_run_status() {
  local result="$1" host_status="$2"
  printf 'key\tvalue\ndriver_exit_code\t%s\nhost_status\t%s\nbuild_intent\t%s\nvm_dir\t%s\n' \
    "$build_status" "$host_status" "$BUILD_INTENT" "$VM_DIR" > "$LOCAL_RUN_DIR/driver_status.tsv"
  {
    printf 'FPGA_RUN %s\n' "$result"
    printf 'driver_exit_code=%s host_status=%s build_intent=%s\n' \
      "$build_status" "$host_status" "$BUILD_INTENT"
    if [[ -f "$LOCAL_RUN_DIR/vivado_summary.txt" ]]; then
      printf '\n'
      cat "$LOCAL_RUN_DIR/vivado_summary.txt"
    fi
  } > "$LOCAL_RUN_DIR/summary.txt"
}

[[ -f config.env ]] || { echo "ERROR: missing config.env; copy config.env.example first" >&2; exit 1; }
set -a; source config.env; set +a

: "${VM:?config.env must set VM (Windows Vivado host)}"
VM_DIR="${PENZAI_FPGA_VM_DIR:-${VM_DIR:-}}"
: "${VM_DIR:?config.env must set VM_DIR (build dir on the VM)}"
[[ "$VM_DIR" =~ ^[A-Za-z0-9._/:-]+$ ]] || {
  echo "ERROR: VM_DIR contains unsupported characters: $VM_DIR" >&2
  exit 1
}
QUALIFIED_VARIANT=f225
VARIANT="${VARIANT:-$QUALIFIED_VARIANT}"
INCREMENTAL="${INCREMENTAL:-0}"
BUILD_INTENT=bitstream

SSH_ARGS=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10)
if [[ -n "${PENZAI_SSH_IDENTITY:-}" ]]; then
  [[ -r "$PENZAI_SSH_IDENTITY" ]] || {
    echo "ERROR: PENZAI_SSH_IDENTITY is not readable: $PENZAI_SSH_IDENTITY" >&2
    exit 1
  }
  SSH_ARGS+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY")
fi
while (( $# > 0 )); do
  case "$1" in
    --incremental) INCREMENTAL=1 ;;
    --route-only) BUILD_INTENT=route-only ;;
    f[0-9]*) VARIANT="$1" ;;
    *) echo "ERROR: unknown argument '$1'" >&2; exit 1 ;;
  esac
  shift
done
[[ "$VARIANT" =~ ^f[0-9]+$ ]] || {
  echo "ERROR: invalid variant '$VARIANT'; expected f<MHz>" >&2
  exit 1
}
case "$INCREMENTAL" in
  0) BUILD_MODE=clean ;;
  1) BUILD_MODE=incremental ;;
  *) echo "ERROR: INCREMENTAL must be 0 or 1" >&2; exit 1 ;;
esac
REPO_ROOT="$(cd ../.. && pwd)"
LOCAL_OUT_ROOT="${PENZAI_FPGA_OUT:-$REPO_ROOT/build/fpga/engine}"
BIT_NAME="penzai-$VARIANT"

# Use the same manifest and basename checks as simulation and synthesis. The VM
# receives a flat rtl/ directory, including the generated register definitions.
source ../verify/production_sources.sh
penzai_load_production_rtl "$REPO_ROOT"
RTL_FILES=()
for file in "${PENZAI_RTL_SOURCES[@]}" "${PENZAI_RTL_HEADERS[@]}"; do
  [[ "${file##*/}" != engine_regs.vh ]] || { echo "ERROR: reserved RTL name engine_regs.vh" >&2; exit 1; }
  RTL_FILES+=("../${file#"$REPO_ROOT/fpga/"}")
done
RTL_FILES+=(../regmap/engine_regs.vh)
BUILD_FILES=(build.tcl build.bat sources.f metrics.tcl ../regmap/engine_address_map.tcl)
INPUT_FILES=(build.sh ../verify/production_sources.sh "${BUILD_FILES[@]}" "${RTL_FILES[@]}")

GIT_COMMIT="$(git rev-parse --short=12 HEAD)"
if [[ -n "$(git status --porcelain -- "${INPUT_FILES[@]}")" ]]; then
  GIT_DIRTY=1
  DIRTY_TAG=-dirty
else
  GIT_DIRTY=0
  DIRTY_TAG=""
fi
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-${GIT_COMMIT}${DIRTY_TAG}-${VARIANT}-${BUILD_MODE}-${BUILD_INTENT}"
LOCAL_RUN_DIR="$LOCAL_OUT_ROOT/runs/$RUN_ID"
mkdir -p "$LOCAL_OUT_ROOT/runs"
mkdir "$LOCAL_RUN_DIR"
SOURCE_FILES="$LOCAL_RUN_DIR/source_files.tsv"
SHA256=(shasum -a 256)
if command -v sha256sum >/dev/null 2>&1; then SHA256=(sha256sum); fi
{
  printf 'path\tsha256\n'
  "${SHA256[@]}" "${INPUT_FILES[@]}" | awk '{print $2 "\t" $1}'
} > "$SOURCE_FILES"
SOURCE_HASH="$("${SHA256[@]}" "$SOURCE_FILES" | awk '{print $1}')"
EXPECTED_RTL_HASHES="$(
  awk -F '\t' '$1 ~ /\.(v|sv|vh)$/ { sub(/^.*\//, "", $1); print $1 "\t" $2 }' "$SOURCE_FILES" |
    LC_ALL=C sort
)"

echo "== sync FPGA inputs -> $VM:$VM_DIR =="
ssh "${SSH_ARGS[@]}" "$VM" "if not exist \"$VM_DIR\" mkdir \"$VM_DIR\""
# Clean rtl/ before sync so a changed RTL_FILES list cannot leave stale modules
# for the remote closure checks to admit.
ssh "${SSH_ARGS[@]}" "$VM" "if exist \"$VM_DIR\\rtl\" rmdir /s /q \"$VM_DIR\\rtl\""
ssh "${SSH_ARGS[@]}" "$VM" "if exist \"$VM_DIR\\rtl\" (echo ERROR: could not reset $VM_DIR\\rtl 1>&2 & exit /b 1)"
ssh "${SSH_ARGS[@]}" "$VM" "mkdir \"$VM_DIR\\rtl\""
scp "${SSH_ARGS[@]}" "${BUILD_FILES[@]}" "$VM:$VM_DIR/"
scp "${SSH_ARGS[@]}" "${RTL_FILES[@]}" "$VM:$VM_DIR/rtl/"

echo "== verify remote RTL closure =="
REMOTE_RTL_HASHES="$(
  ssh "${SSH_ARGS[@]}" "$VM" \
    "powershell.exe -NoProfile -NonInteractive -Command \"Get-ChildItem '$VM_DIR/rtl' -File | ForEach-Object { Write-Output (\$_.Name + [char]9 + (Get-FileHash -Algorithm SHA256 \$_.FullName).Hash.ToLowerInvariant()) }\"" |
    LC_ALL=C tr -d '\r' |
    LC_ALL=C sort
)"
if [[ "$REMOTE_RTL_HASHES" != "$EXPECTED_RTL_HASHES" ]]; then
  echo "ERROR: remote RTL names or hashes differ from the closed local input set" >&2
  diff -u \
    <(printf '%s\n' "$EXPECTED_RTL_HASHES") \
    <(printf '%s\n' "$REMOTE_RTL_HASHES") >&2 || true
  exit 1
fi
echo "Verified ${#RTL_FILES[@]} remote RTL files"

echo "== Vivado build run=$RUN_ID variant=$VARIANT mode=$BUILD_MODE intent=$BUILD_INTENT on $VM =="
build_status=0
ssh "${SSH_ARGS[@]}" "$VM" \
  "cd $VM_DIR && build.bat $VARIANT $BUILD_MODE $RUN_ID $GIT_COMMIT $GIT_DIRTY $SOURCE_HASH $BUILD_INTENT" || build_status=$?

echo "== fetch run artifacts -> $LOCAL_RUN_DIR =="
# Fetch partial runs too: manifests, metrics, and early reports are useful when a gate fails.
fetch_status=0
scp "${SSH_ARGS[@]}" "$VM:$VM_DIR/out/runs/$RUN_ID/*" "$LOCAL_RUN_DIR/" || fetch_status=$?
normalize_text_dir "$LOCAL_RUN_DIR"
if [[ -f "$LOCAL_RUN_DIR/summary.txt" ]]; then
  mv "$LOCAL_RUN_DIR/summary.txt" "$LOCAL_RUN_DIR/vivado_summary.txt"
fi

if (( build_status != 0 )); then
  write_run_status FAIL remote_driver_failed
  echo "ERROR: Vivado build failed (status $build_status); artifacts are in $LOCAL_RUN_DIR" >&2
  exit "$build_status"
fi

if (( fetch_status != 0 )); then
  write_run_status FAIL incomplete_fetch
  echo "ERROR: could not fetch the complete run $RUN_ID" >&2
  exit "$fetch_status"
fi

# A stale run must never replace the deployable bitstream.
if ! awk -F '\t' -v id="$RUN_ID" -v variant="$VARIANT" -v mode="$BUILD_MODE" \
    -v intent="$BUILD_INTENT" -v hash="$SOURCE_HASH" -v commit="$GIT_COMMIT" -v dirty="$GIT_DIRTY" '
  BEGIN {
    expected["run_id"] = id; expected["variant"] = variant; expected["build_mode"] = mode
    expected["git_commit"] = commit; expected["git_dirty"] = dirty
    expected["build_intent"] = intent; expected["source_sha256"] = hash; expected["status"] = "vivado_pass"
  }
  $1 in expected { if ($2 != expected[$1]) exit 1; seen[$1]++ }
  END { for (key in expected) if (seen[key] != 1) exit 1 }
' "$LOCAL_RUN_DIR/manifest.tsv"; then
  write_run_status FAIL invalid_manifest
  echo "ERROR: fetched Vivado manifest does not match run $RUN_ID" >&2
  exit 1
fi

if [[ "$BUILD_INTENT" == route-only ]]; then
  if [[ ! -s "$LOCAL_RUN_DIR/routed.dcp" ]]; then
    write_run_status FAIL invalid_route_artifacts
    echo "ERROR: successful route-only build did not fetch a valid checkpoint bundle" >&2
    exit 1
  fi
  write_run_status PASS complete_route_only
  echo "Timing-only run completed; no bitstream or promotion. Run artifacts: $LOCAL_RUN_DIR"
  exit 0
fi

echo "== validate fetched bitstream artifacts =="
for ext in bit bit.bin; do
  src="$LOCAL_RUN_DIR/$BIT_NAME.$ext"
  if [[ ! -s "$src" ]]; then
    write_run_status FAIL missing_artifact
    echo "ERROR: successful build did not fetch $src" >&2
    exit 1
  fi
done
if [[ "$VARIANT" != "$QUALIFIED_VARIANT" || "$BUILD_MODE" != clean ]]; then
  write_run_status PASS complete_unpromoted
  echo "Run completed but was not promoted: production requires a clean $QUALIFIED_VARIANT build"
  echo "Run artifacts: $LOCAL_RUN_DIR"
  exit 0
fi
echo "== promote deployable bitstream -> $LOCAL_OUT_ROOT =="
for ext in bit bit.bin; do
  src="$LOCAL_RUN_DIR/$BIT_NAME.$ext"
  cp "$src" "$LOCAL_OUT_ROOT/$BIT_NAME.$ext"
done
write_run_status PASS complete
ln -sfn "runs/$RUN_ID" "$LOCAL_OUT_ROOT/latest"
ls -la "$LOCAL_OUT_ROOT/$BIT_NAME.bit.bin"
echo "Run artifacts: $LOCAL_RUN_DIR"
echo "Done. Deploy with: ./deploy.sh $VARIANT"
