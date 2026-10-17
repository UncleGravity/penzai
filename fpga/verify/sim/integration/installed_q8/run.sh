#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
if [[ $# -gt 1 ]]; then
  echo "usage: $0 [generated-recipes.hex]" >&2
  exit 2
fi
if [[ $# -eq 1 ]]; then
  recipe_file="$1"
else
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-installed-q8.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
  recipe_file="$work/recipes.hex"
  "${ZIG:-zig}" run --dep runner --dep shared -Mroot="$here/recipes.zig" \
    --dep shared -Mrunner="$repo/host/engine/runner.zig" \
    -Mshared="$repo/shared/root.zig" > "$recipe_file"
fi
[[ "$(wc -l < "$recipe_file")" -eq 454 ]]
mkdir -p "$repo/.zig-cache/fpga-verify/installed-q8"
bash "$here/../datapath/run.sh" +q8views +recipes="$recipe_file" | \
  tee "$repo/.zig-cache/fpga-verify/installed-q8/results.log"
