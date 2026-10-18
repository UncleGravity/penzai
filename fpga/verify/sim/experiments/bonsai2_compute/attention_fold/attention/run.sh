#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-attention-fold/attention}"
fixture="${1:-$repo/.zig-cache/bonsai2-attention256/official.bin}"
baseline="${BASELINE_REV:-0b58e05ab82b6b608b1ed76ce7243d8298ad20a3}"
mkdir -p "$work"
python3 "$here/verify.py" "$repo" "$here" "$work" "$fixture" "$baseline"
