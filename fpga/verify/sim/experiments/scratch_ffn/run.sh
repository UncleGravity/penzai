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
  work="$(mktemp -d "${TMPDIR:-/tmp}/penzai-scratch-ffn.XXXXXX")"
  trap 'rm -rf "$work"' EXIT
  recipe_file="$work/recipes.hex"
  "${ZIG:-zig}" run --dep runner -Mroot="$here/recipes.zig" \
    --dep shared -Mrunner="$repo/host/engine/runner.zig" \
    -Mshared="$repo/shared/root.zig" > "$recipe_file"
fi
# Share the real-arena fixture, arithmetic oracle and source closure with the
# projection pilot. Only the loaded program and verification mode differ.
PENZAI_SCRATCH_MODE=ffn bash "$here/../scratch_projection/run.sh" "$recipe_file"
